//! The GPU route of `cargo xtask gen`: the kernel family of
//! design decision D11, walked from the stage 1 that the catalog writes to the PTX
//! file a host loads. A CPU listing goes through `llc` for one x86 or Arm feature
//! set; a kernel goes through the passes of the `gpu` dialect, the same `llc` with
//! the NVPTX target, and `ptxas`.
//!
//! The route is the one `docs/research-cuda-route.md` proved and
//! `research/cuda/gpu1/gpu1.sh` walks by hand, in the same order:
//!
//! 1. `sortnet-opt --sortnet-to-gpu`: the multi stage 1 to a kernel of a `gpu`
//!    module.
//! 2. `mlir-opt --convert-gpu-to-nvvm --convert-scf-to-cf --convert-cf-to-llvm`:
//!    the `gpu` ops to NVVM, and the control flow of the guard that leaves a
//!    thread past the end of the batch to branches the LLVM dialect knows.
//! 3. The kernel lifted to module scope, which [`unwrap_kernel`] explains.
//! 4. `mlir-translate --mlir-to-llvmir`.
//! 5. `llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75`: the PTX. Design decision D12
//!    fixes the GPU, and with it the architecture.
//! 6. `ptxas -arch=sm_75 -v` and `cuobjdump -sass`: what the kernel costs. These
//!    two need the CUDA toolkit. A machine without it, a CI runner among them,
//!    still gets every CPU listing and every PTX file: this step is skipped,
//!    one warning is printed, and no count table is written.
//!
//! What each tool writes is kept for the next run like every other stage
//! ([`crate::cache`]), keyed on the stage, the bytes of the tool, the flags and the
//! text the tool read. No file of the family reaches a crate: the family is not
//! released (design decision D25), and the execution check of
//! `crates/sort-functions/sortnet-mlir/tests/gpu.rs` loads the PTX itself.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cache::{Cache, Stage};
use crate::catalog::{self, Order, gpu_keys_per_thread, gpu_threads_per_array};
use crate::generation::{Comment, MLIR_DIR, Origin, Output, Tools, banner};
use crate::select::fingerprint;
use crate::toolchain::{Cuda, Toolchain};

/// The folder of the PTX files, one per kernel.
const PTX_DIR: &str = "generated/ptx";
/// The table of what the CUDA tools report for each kernel. It stands beside the
/// table of the CPU listings rather than inside it, because its columns count the
/// instructions of a GPU rather than of a vector register.
const GPU_COUNTS_MD: &str = "generated/gpu-counts.md";
/// The list the execution check of `crates/sort-functions/sortnet-mlir/tests/gpu.rs` includes, one
/// line per kernel.
const GPU_FUNCTIONS_RS: &str = "generated/rust/gpu_functions.rs";

/// The pass that writes the kernel.
const TO_GPU: [&str; 1] = ["--sortnet-to-gpu"];

/// The passes from the `gpu` dialect and the `scf.for` of the stage 1 to the LLVM
/// dialect. `mlir-translate` stops at the `scf.if` of the guard and at the
/// `cf.cond_br` that replaces it, so both reach `llvm` ops here
/// (`docs/research-cuda-route.md`).
const GPU_TO_LLVM: [&str; 3] = [
    "--convert-gpu-to-nvvm",
    "--convert-scf-to-cf",
    "--convert-cf-to-llvm",
];

/// The `llc` flags of the PTX stage. The NVPTX target of the same toolchain that
/// writes the CPU listings writes the PTX, and `-mcpu=` names the architecture of
/// the GPU that design decision D12 picked.
pub(crate) const GPU_LLC_FLAGS: [&str; 3] = ["-O3", "-mtriple=nvptx64-nvidia-cuda", "-mcpu=sm_75"];

/// The `ptxas` flags. The `-v` report is the one place the run reads the registers,
/// the stack frame and the spills of a kernel from.
const PTXAS_FLAGS: [&str; 2] = ["-arch=sm_75", "-v"];

/// The `cuobjdump` flag that prints the SASS of a cubin.
const SASS_FLAG: &str = "-sass";

/// The comment of the MLIR files of the route.
const MLIR_COMMENT: Comment = Comment::Line("//");
/// The comment of the LLVM IR file of the route.
const LLVM_COMMENT: Comment = Comment::Line(";");
/// The comment of a PTX file.
const PTX_COMMENT: Comment = Comment::Line("//");

/// What a run of the route wrote.
#[derive(Default)]
pub(crate) struct Written {
    /// Every generated file of the family.
    pub(crate) outputs: Vec<Output>,
    /// The sentence the run prints once, for the machine that holds no CUDA
    /// toolkit: the PTX of the family was written and its count table was not.
    pub(crate) warning: Option<String>,
}

/// One kernel of the family and what the tools reported for it.
struct Kernel {
    /// The symbol, which is the name of the kernel inside the PTX and the name of
    /// its PTX file.
    symbol: String,
    /// The Rust type of one key, as the execution check names it.
    keys_type: &'static str,
    /// The keys of one array.
    length: u16,
    /// The keys one thread holds.
    keys_per_thread: u16,
    /// The neighbouring threads that hold one array.
    threads: u16,
    /// The order the kernel sorts in.
    order: Order,
    /// What the CUDA tools reported, or `None` when the machine holds no toolkit.
    measures: Option<Measures>,
}

/// What the two tools of the CUDA toolkit report for one kernel.
struct Measures {
    /// The instructions of the PTX.
    ptx: usize,
    /// The instructions of the SASS.
    sass: usize,
    /// The registers one thread gets.
    registers: usize,
    /// The bytes of stack frame one thread gets.
    stack: usize,
    /// The bytes the register allocator left on the stack and read back.
    spills: usize,
}

/// `outputs` lowers every case the pass `--sortnet-to-gpu` answers and writes its
/// stage files, its PTX, its row of the count table, and the list the execution
/// check includes.
///
/// The CUDA toolkit is optional: without it the PTX of every kernel is still
/// written, because `llc` holds the NVPTX target, and only the two stages that ask
/// `ptxas` and `cuobjdump` what the kernel costs are skipped. That skip is a
/// warning and never an error, so a machine with no CUDA toolkit still generates
/// the whole catalog.
pub(crate) fn outputs(
    root: &Path,
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cache: Option<&Cache>,
    cuda: Option<&Cuda>,
) -> Result<Written, String> {
    let functions = catalog::gpu_functions(root)?;
    let route = Route {
        tools: Tools {
            toolchain,
            sortnet_opt,
            cache,
        },
        cuda,
    };
    let mut outputs = Vec::new();
    let mut kernels = Vec::new();
    for (index, function) in functions.iter().enumerate() {
        anstream::eprintln!(
            "kernel {}/{}/{}: {}",
            index + 1,
            functions.len(),
            crate::catalog::GPU_ARCH,
            function.symbol,
        );
        let variant = function
            .gpu_variant()
            .ok_or_else(|| format!("{} holds no network for its kernel", function.symbol))?;
        let stage1 = function.stage1_kernel(variant)?;
        let kernel = route.run(Stage::Gpu, &TO_GPU, &stage1)?;
        let nvvm = route.run(Stage::Nvvm, &GPU_TO_LLVM, &kernel)?;
        let flat = unwrap_kernel(&nvvm);
        let ll = route.run(Stage::Translate, &["--mlir-to-llvmir"], &flat)?;
        let ptx = route.run(Stage::Llc, &GPU_LLC_FLAGS, &ll)?;
        let name = function.symbol.as_str();
        let stage1_name = format!("{MLIR_DIR}/{name}.sortnet.mlir");
        let kernel_name = format!("{MLIR_DIR}/{name}.gpu.mlir");
        let nvvm_name = format!("{MLIR_DIR}/{name}.nvvm.mlir");
        let ll_name = format!("{MLIR_DIR}/{name}.ll");
        outputs.extend([
            Output {
                path: Path::new(MLIR_DIR).join(format!("{name}.sortnet.mlir")),
                text: banner(MLIR_COMMENT, Some(Origin::MadeFrom(&variant.describe()))) + &stage1,
            },
            Output {
                path: Path::new(MLIR_DIR).join(format!("{name}.gpu.mlir")),
                text: banner(MLIR_COMMENT, Some(Origin::MadeFrom(&stage1_name))) + &kernel,
            },
            Output {
                path: Path::new(MLIR_DIR).join(format!("{name}.nvvm.mlir")),
                text: banner(MLIR_COMMENT, Some(Origin::MadeFrom(&kernel_name))) + &nvvm,
            },
            Output {
                path: Path::new(MLIR_DIR).join(format!("{name}.ll")),
                text: banner(LLVM_COMMENT, Some(Origin::MadeFrom(&nvvm_name))) + &ll,
            },
            Output {
                path: Path::new(PTX_DIR).join(format!("{name}.ptx")),
                text: banner(PTX_COMMENT, Some(Origin::MadeFrom(&ll_name))) + &ptx,
            },
        ]);
        kernels.push(Kernel {
            symbol: function.symbol.clone(),
            keys_type: function.element.rust_type(),
            length: function.length(),
            keys_per_thread: gpu_keys_per_thread(function.length()),
            threads: gpu_threads_per_array(function.length()),
            order: function.order,
            measures: route.measures(&ptx)?,
        });
    }
    let warning = cuda.map(|_| None).unwrap_or_else(|| {
        Some(format!(
            "no CUDA toolkit with bin/ptxas and bin/cuobjdump: the {} kernels of {PTX_DIR}/ \
             were written, and the counts of {GPU_COUNTS_MD} were not. Run with --cuda-home \
             <folder> to name the folder of a toolkit that holds both tools.",
            kernels.len(),
        ))
    });
    if kernels.iter().any(|kernel| kernel.measures.is_some()) {
        outputs.push(Output {
            path: PathBuf::from(GPU_COUNTS_MD),
            text: table(&kernels),
        });
    }
    outputs.push(Output {
        path: PathBuf::from(GPU_FUNCTIONS_RS),
        text: kernel_list(&kernels),
    });
    Ok(Written { outputs, warning })
}

/// The programs one kernel's route runs, which every stage of the run shares, beside
/// the CUDA toolkit of the machine. The programs come from the one place a run gets its
/// tools, [`crate::generation::tools`], and the route of a CPU listing runs the same
/// ones.
struct Route<'a> {
    /// The toolchain, the `mlir-opt` of the dialect, and the cache of the run.
    tools: Tools<'a>,
    /// The CUDA toolkit, or `None` for a machine that holds none.
    cuda: Option<&'a Cuda>,
}

impl Route<'_> {
    /// `run` returns the text that the tool of `stage` writes for `stdin` under
    /// `args`, kept and read back by the cache of the run. The two stages of the
    /// CUDA toolkit answer through [`Route::measures`] instead, over a cubin file.
    fn run(&self, stage: Stage, args: &[&str], stdin: &str) -> Result<String, String> {
        self.tools.run(stage, args, stdin)
    }

    /// `measures` returns what the two tools of the CUDA toolkit say about `ptx`,
    /// and `None` when the machine holds no toolkit. Both answers are kept for the
    /// next run under the same PTX text, the same flags, and the same bytes of the
    /// tool that wrote it.
    fn measures(&self, ptx: &str) -> Result<Option<Measures>, String> {
        let Some(cuda) = self.cuda else {
            return Ok(None);
        };
        let report_inputs: Vec<&str> = PTXAS_FLAGS.iter().copied().chain([ptx]).collect();
        let sass_inputs: Vec<&str> = [SASS_FLAG, ptx].into();
        let held = self
            .tools
            .cache
            .and_then(|cache| cache.get(Stage::Ptxas, &report_inputs))
            .zip(
                self.tools
                    .cache
                    .and_then(|cache| cache.get(Stage::Sass, &sass_inputs)),
            );
        let (report, sass) = match held {
            Some(both) => both,
            None => {
                let both = self.assemble(cuda, ptx)?;
                if let Some(cache) = self.tools.cache {
                    cache.put(Stage::Ptxas, &report_inputs, &both.0);
                    cache.put(Stage::Sass, &sass_inputs, &both.1);
                }
                both
            }
        };
        let (registers, stack, spills) = ptxas_report(&report)?;
        Ok(Some(Measures {
            ptx: ptx_instructions(ptx),
            sass: sass_instructions(&sass),
            registers,
            stack,
            spills,
        }))
    }

    /// `assemble` runs `ptxas` over `ptx` into a cubin outside the repository, and
    /// `cuobjdump` over that cubin. It returns the `-v` report `ptxas` wrote and the
    /// SASS listing of the cubin; both tools answer on standard output, which is why
    /// neither needs its standard error read. The cubin is a step of the route and
    /// not a file of the run, so it goes, together with the folder that held it, as
    /// soon as both tools have read it.
    fn assemble(&self, cuda: &Cuda, ptx: &str) -> Result<(String, String), String> {
        let folder = std::env::temp_dir()
            .join("sort-network-mlir")
            .join("gpu-cubins");
        std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        let cubin = folder.join(format!(
            "{}-{}.cubin",
            std::process::id(),
            fingerprint([ptx])
        ));
        let cubin_text = cubin.to_string_lossy().replace('\\', "/");
        let mut args = PTXAS_FLAGS.to_vec();
        args.push("-o");
        args.push(&cubin_text);
        // The `-` stands for the PTX on standard input, which is where the run
        // holds it.
        args.push("-");
        let began = Instant::now();
        let report = cuda.run("ptxas", &args, ptx.as_bytes())?;
        let ptxas_secs = began.elapsed().as_secs_f64();
        let began = Instant::now();
        let sass = cuda.run("cuobjdump", &[SASS_FLAG, &cubin_text], b"")?;
        let sass_secs = began.elapsed().as_secs_f64();
        if let Some(cache) = self.tools.cache {
            cache.ran(Stage::Ptxas, ptxas_secs);
            cache.ran(Stage::Sass, sass_secs);
        }
        let _ = std::fs::remove_file(&cubin);
        Ok((report, sass))
    }
}

/// `unwrap_kernel` returns the kernel of the `gpu.module` that `mlir-opt` printed,
/// inside a plain `module` of its own. `mlir-translate` translates no kernel that
/// sits in a `gpu.module`: it reports success and writes an LLVM module with no
/// function in it, which is why the route lifts the kernel to module scope
/// (`docs/research-cuda-route.md`). The two wrappers are dropped by counting
/// braces: the line of a wrapper and the line that closes it go, and every line of
/// the kernel stays.
fn unwrap_kernel(text: &str) -> String {
    let mut out = String::from("module {\n");
    let mut depth = 0usize;
    for line in text.lines() {
        let before = depth;
        let opens = line.matches('{').count();
        let closes = line.matches('}').count().min(before);
        depth = before + opens - closes;
        // The line of the top `module`, the line of the `gpu.module`, and the
        // closing brace of each of the two.
        let wrapper = before == 0
            || (before == 1 && (line.contains("gpu.module") || depth == 0))
            || (before == 2 && depth == 1);
        if wrapper {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

/// `ptx_instructions` counts the instructions of `ptx`: every line that ends in a
/// semicolon and is neither a directive, which starts with a dot, nor a comment.
/// The register declarations and the debug lines then stay out, so the count says
/// what the kernel runs rather than what the file holds.
fn ptx_instructions(ptx: &str) -> usize {
    ptx.lines()
        .map(str::trim)
        .filter(|line| line.ends_with(';') && !line.starts_with('.') && !line.starts_with("//"))
        .count()
}

/// `sass_instructions` counts the instructions of a `cuobjdump -sass` listing. The
/// tool prints one per line, each behind the address of its word.
fn sass_instructions(sass: &str) -> usize {
    sass.lines()
        .filter(|line| {
            // One word of the machine code: its address in hex between slashes,
            // and the instruction the tool read out of it behind that.
            let Some(rest) = line.trim_start().strip_prefix("/*") else {
                return false;
            };
            let Some(at) = rest.find("*/") else {
                return false;
            };
            !rest[..at].is_empty() && rest[..at].chars().all(|digit| digit.is_ascii_hexdigit())
        })
        .count()
}

/// `ptxas_report` returns the registers, the stack frame and the spill bytes that
/// the `-v` report of `ptxas` holds. A report naming none of the three is an error:
/// the run asked the tool what it spent on the kernel.
fn ptxas_report(report: &str) -> Result<(usize, usize, usize), String> {
    let need = |needle: &str| {
        number_before(report, needle)
            .ok_or_else(|| format!("the ptxas report holds no \"{needle}\":\n{report}"))
    };
    Ok((
        need(" registers")?,
        need("bytes stack frame")?,
        need("bytes spill stores")?,
    ))
}

/// `number_before` returns the number that stands in front of `needle`, or nothing
/// when the report holds no such phrase, or no number in front of it.
fn number_before(text: &str, needle: &str) -> Option<usize> {
    let at = text.find(needle)?;
    let token = text[..at].split_whitespace().next_back()?;
    token.parse().ok()
}

/// `table` returns the markdown table of the kernels, one row per case.
fn table(kernels: &[Kernel]) -> String {
    let mut text = banner(Comment::Html, None);
    text.push_str(
        "\n\
         # GPU kernel counts\n\
         \n\
         One row per kernel of the GPU family of design decision D11, which\n\
         `cargo xtask gen` writes as one PTX file under `generated/ptx/`. A kernel\n\
         sorts many arrays in one launch: `Threads` neighbouring threads of a warp\n\
         hold one array, each in `Keys per thread` of its own registers, and one\n\
         warp of 32 threads holds the rest of the block (design decision D11, option\n\
         B, and docs/gpu-lowering.md).\n\
         \n\
         \"PTX instructions\" counts the instructions of the file `llc` wrote, and\n\
         \"SASS instructions\" the words `cuobjdump` disassembles from the cubin\n\
         that `ptxas` built of it. The last three columns are the `-v` report of\n\
         `ptxas -arch=sm_75`: the registers one thread gets, the bytes of stack\n\
         frame it gets, and the bytes the register allocator left there and read\n\
         back. A kernel that spills has too few register slots to keep its keys in\n\
         registers, which is how the 64-bit case of docs/gpu-lowering.md reads.\n\
         \n",
    );
    text.push_str(
        "| Kernel | Keys | Keys per thread | Threads | PTX instructions | SASS \
         instructions | Registers | Stack bytes | Spill bytes |\n\
         | ------ | ---- | --------------- | ------- | ---------------- | \
         ---------------- | --------- | ----------- | ----------- |\n",
    );
    let cell =
        |value: Option<usize>| value.map_or_else(|| "-".to_string(), |value| value.to_string());
    for kernel in kernels {
        let measured = |get: fn(&Measures) -> usize| kernel.measures.as_ref().map(get);
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |",
            kernel.symbol,
            kernel.length,
            kernel.keys_per_thread,
            kernel.threads,
            cell(measured(|m| m.ptx)),
            cell(measured(|m| m.sass)),
            cell(measured(|m| m.registers)),
            cell(measured(|m| m.stack)),
            cell(measured(|m| m.spills)),
        );
    }
    text
}

/// `kernel_list` returns the list the execution check of
/// `crates/sort-functions/sortnet-mlir/tests/gpu.rs` includes: one line per kernel, naming the symbol
/// the host loads by, the Rust type of its keys, the keys of one array, the
/// threads that hold one array, and the order the kernel sorts in. The check reads
/// `generated/ptx/<symbol>.ptx`, so no line repeats that name.
fn kernel_list(kernels: &[Kernel]) -> String {
    let mut text = banner(MLIR_COMMENT, Some(Origin::MadeFrom(PTX_DIR)));
    text.push_str("gpu_kernels! {\n");
    for kernel in kernels {
        let order = match kernel.order {
            Order::Ascending => "ascending",
            Order::Descending => "descending",
        };
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {}, {}, {}, {};",
            kernel.symbol, kernel.keys_type, kernel.length, kernel.threads, order,
        );
    }
    text.push_str("}\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fixtures, repository_root};

    /// The kernel MLIR one case of the family reaches after the two passes, as
    /// `mlir-opt` prints it: the two wrappers and the kernel inside them.
    const NVVM: &str = "module {\n  gpu.module @sortnet_gpu {\n    \
                        gpu.func @k(%arg0: memref<?xi32>, %arg1: i32) kernel {\n      \
                        %0 = llvm.mlir.constant(1 : i32) : i32\n      llvm.return\n    }\n  \
                        }\n}\n";

    /// The lift keeps the kernel and drops the two wrappers, which is what lets
    /// `mlir-translate` see the function at all.
    #[test]
    fn the_kernel_of_the_gpu_module_reaches_module_scope() {
        let flat = unwrap_kernel(NVVM);
        assert!(flat.starts_with("module {\n"), "{flat}");
        assert!(flat.ends_with("}\n"), "{flat}");
        assert!(
            flat.contains("gpu.func @k(%arg0: memref<?xi32>, %arg1: i32) kernel {"),
            "the kernel survives the lift:\n{flat}",
        );
        assert!(flat.contains("llvm.mlir.constant"), "{flat}");
        assert!(!flat.contains("gpu.module"), "the wrapper is gone:\n{flat}");
        assert_eq!(
            flat.matches('{').count(),
            flat.matches('}').count(),
            "the braces of the lifted file balance:\n{flat}",
        );
    }

    /// The count of a PTX file leaves the directives, the comments and the label
    /// lines out, and counts the instruction a predicate guards.
    #[test]
    fn the_ptx_count_reads_instructions_and_not_the_file_of_them() {
        let ptx = "// Generated by LLVM NVPTX Back-End\n\
                   .version 6.3\n\
                   .target sm_75\n\
                   \t.reg .b32 %r<8>;\n\
                   \tmov.u32 \t%r1, %ctaid.x;\n\
                   \t@%p2 bra \t$L__BB0_3;\n\
                   \tmin.u32 \t%r2, %r1, %r3;\n\
                   \tshfl.sync.bfly.b32 \t%r4, %r2, 1, 31, -1;\n\
                   $L__BB0_2:\n";
        assert_eq!(ptx_instructions(ptx), 4);
    }

    /// The count of a SASS listing counts the words `cuobjdump` printed and none
    /// of the lines around them.
    #[test]
    fn the_sass_count_reads_the_words_and_not_the_header() {
        let sass = "\nFatbin elf code:\n================\ncode for sm_75\n\t.codegen 7, \
                    sm=75\t\n\n\t\t/*0000*/                   S2R R0, SR_TID.X ;\n\
                    \t\t/*0008*/                   IMAD R4, R3, 0x20, R0 ;\n\
                    \t\t/*0010*/                   SHFL.BFLY PT, R7, R2, 0x1, 0x1f ;\n";
        assert_eq!(sass_instructions(sass), 3);
    }

    /// The three numbers of the run come out of the report `ptxas` printed, and a
    /// report that names none of them is an error rather than a row of zeros.
    #[test]
    fn the_ptxas_report_gives_the_registers_the_stack_and_the_spills() {
        let report = "ptxas info    : 0 bytes gmem\n\
                      ptxas info    : Compiling entry function \
                      'sortnet_gpu_sort_u64_64_asc_sm75_v0_1' for 'sm_75'\n\
                      ptxas info    : Function properties for \
                      sortnet_gpu_sort_u64_64_asc_sm75_v0_1\n\
                      32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n\
                      ptxas info    : Used 131 registers, used 0 barriers, 396 bytes cmem[0]\n\
                      ptxas info    : Compile time = 12.000 ms\n";
        assert_eq!(
            ptxas_report(report).expect("the report names all three"),
            (131, 32, 16)
        );
        assert!(ptxas_report("ptxas info    : 0 bytes gmem\n").is_err());
    }

    /// A kernel of 16 keys runs on two threads of eight keys each, of 32 keys on
    /// two of sixteen, and of 64 keys on four of sixteen. The pass derives the same
    /// geometry from the size, and a host that launched over a different one would
    /// leave threads of the batch unsorted.
    #[test]
    fn the_geometry_of_a_kernel_follows_from_its_size() {
        assert_eq!(gpu_keys_per_thread(16), 8);
        assert_eq!(gpu_threads_per_array(16), 2);
        assert_eq!(gpu_keys_per_thread(32), 16);
        assert_eq!(gpu_threads_per_array(32), 2);
        assert_eq!(gpu_keys_per_thread(64), 16);
        assert_eq!(gpu_threads_per_array(64), 4);
    }

    /// The family holds one kernel per case the pass answers: the three sizes in
    /// both orders of both signednesses of a 32-bit key, and the same of a 64-bit
    /// key at 64 keys alone. Each name carries its type, its size, its order, its
    /// architecture and its version, which is what a host loads a kernel by.
    #[test]
    fn the_family_holds_one_kernel_per_case_the_pass_answers() {
        let functions = fixtures::gpus();
        assert_eq!(functions.len(), 16);
        for function in functions {
            assert_eq!(
                function.family(),
                catalog::Kind::GpuSort,
                "{}",
                function.symbol
            );
            assert!(
                function.feature_sets().is_empty(),
                "{} of the GPU family builds at no CPU feature set",
                function.symbol,
            );
            assert!(
                function.symbol.starts_with("sortnet_gpu_sort_")
                    && function.symbol.ends_with("_sm75_v0_1"),
                "{} names its type, its size, its order, its architecture and its version",
                function.symbol,
            );
            assert!(
                function.gpu_variant().is_some(),
                "{} holds the one network its kernel applies",
                function.symbol,
            );
            assert_eq!(
                gpu_keys_per_thread(function.length()) * gpu_threads_per_array(function.length()),
                function.length(),
                "{} tiles its array of {} keys with no register left over",
                function.symbol,
                function.length(),
            );
        }
        let names: Vec<&str> = functions
            .iter()
            .map(|function| function.symbol.as_str())
            .collect();
        for case in [
            "sortnet_gpu_sort_u32_16_asc_sm75_v0_1",
            "sortnet_gpu_sort_i32_32_desc_sm75_v0_1",
            "sortnet_gpu_sort_u64_64_asc_sm75_v0_1",
            "sortnet_gpu_sort_i64_64_desc_sm75_v0_1",
        ] {
            assert!(names.contains(&case), "{case} is a case of the family");
        }
    }

    /// The stage 1 of a kernel is the multi form of one apply, which is the shape
    /// `--sortnet-to-gpu` reads: a function of the module holding one apply, its
    /// array cast to the span of the batch and walked one array at a time. The pass
    /// names the kernel after that function, so the two names are one name.
    #[test]
    fn the_stage_one_of_a_kernel_is_the_multi_form_the_pass_reads() {
        let function = fixtures::gpus()
            .iter()
            .find(|function| function.symbol == "sortnet_gpu_sort_u32_32_asc_sm75_v0_1")
            .expect("the 32-key unsigned ascending case is a case of the family");
        let variant = function.gpu_variant().expect("one network");
        let stage1 = function
            .stage1_kernel(variant)
            .expect("the multi form names its function");
        assert!(
            stage1.contains(
                "func.func @sortnet_gpu_sort_u32_32_asc_sm75_v0_1(%first: memref<32xi32>, \
                 %count: index, %stride: index)"
            ),
            "the pass names the kernel after the function the apply sat in:\n{stage1}",
        );
        assert!(stage1.contains("memref.reinterpret_cast"), "{stage1}",);
        assert!(
            !stage1.contains("sortnet_gpu_sort_u32_32_asc_sm75_v0_1_multi"),
            "the kernel carries the name of its case and not the name of the multi form, \
             which the host of a kernel knows nothing about:\n{stage1}",
        );
        assert!(stage1.contains("scf.for %array"), "{stage1}");
        assert_eq!(stage1.matches("sortnet.apply").count(), 1, "{stage1}");
        assert!(stage1.contains("order = ascending"), "{stage1}");
        assert!(stage1.contains("signedness = unsigned"), "{stage1}");
    }

    /// The list the execution check includes names each kernel once, with the four
    /// facts the check cannot read out of a PTX file: its type, its size, the
    /// threads of one array, and its order.
    #[test]
    fn the_list_names_every_kernel_and_what_the_check_cannot_read_from_the_ptx() {
        let kernels = [Kernel {
            symbol: "sortnet_gpu_sort_i32_16_desc_sm75_v0_1".to_string(),
            keys_type: "i32",
            length: 16,
            keys_per_thread: 8,
            threads: 2,
            order: Order::Descending,
            measures: None,
        }];
        assert_eq!(
            kernel_list(&kernels),
            "// Generated by cargo xtask gen from generated/ptx. Do not edit by hand.\n\
             gpu_kernels! {\n    \
             sortnet_gpu_sort_i32_16_desc_sm75_v0_1, i32, 16, 2, descending;\n}\n",
        );
    }

    /// Every tool of the route answers for every kernel of the family, and the PTX
    /// of each kernel names the kernel the host loads it by. The plain test run
    /// cannot ask this, because it may run on a machine that holds no LLVM and no
    /// CUDA toolkit; `cargo test -p xtask --bin xtask -- --ignored` asks it on the
    /// machine that holds both.
    #[test]
    #[ignore = "runs sortnet-opt, mlir-opt, mlir-translate, llc, ptxas and cuobjdump"]
    fn every_tool_of_the_route_answers_for_every_kernel() {
        let root = repository_root();
        let (toolchain, sortnet_opt) =
            crate::generation::tools(&root, None).expect("the toolchain and sortnet-opt stand");
        let cuda = Cuda::find(None);
        let cache = Cache::off(&toolchain, &sortnet_opt, cuda.as_ref());
        let written = outputs(&root, &toolchain, &sortnet_opt, Some(&cache), cuda.as_ref())
            .expect("the route answers for every kernel of the family");
        let table = usize::from(cuda.is_some());
        assert_eq!(
            written.outputs.len(),
            16 * 5 + table + 1,
            "five stage files per kernel, the count table where a CUDA toolkit stands, \
             and the list the execution check includes",
        );
        for output in &written.outputs {
            let name = output.path.display();
            assert!(!output.text.trim().is_empty(), "{name} holds nothing");
            if output
                .path
                .extension()
                .is_some_and(|suffix| suffix == "ptx")
            {
                let symbol = output
                    .path
                    .file_stem()
                    .expect("a PTX file is named after its kernel")
                    .to_string_lossy();
                assert!(
                    output.text.contains(&format!(".visible .entry {symbol}(")),
                    "the PTX names its kernel, which is the name a host loads it by: {name}",
                );
            }
        }
    }
}
