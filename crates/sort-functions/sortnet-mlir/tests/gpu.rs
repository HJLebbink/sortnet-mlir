//! The GPU kernels of design decision D11, checked on the GPU of design decision D12.
//!
//! `cargo xtask gen` writes one PTX file per case the pass `--sortnet-to-gpu`
//! answers (`xtask/src/gpu.rs`). The file runs each case: the file loads the PTX
//! through the CUDA driver API, sorts [`ARRAYS`] arrays of random, all-equal,
//! sorted and reversed keys in place, and compares every answer with the
//! reference sort of `sortnet_testkit` for the input. Host and kernel agree on the
//! launch by construction: `threads` neighbouring threads hold one array
//! (`docs/gpu-lowering.md`), so a batch needs `arrays * threads` threads, of
//! [`BLOCK`] to a block.
//!
//! The checks are `#[ignore]`d, because a machine without the GPU of design
//! decision D12 must still run the whole suite: a GTX 1630 is the only GPU the
//! project measures on, and most machines hold none. Run the checks
//! with `cargo test -p sortnet-mlir --test gpu -- --ignored`. The file is written for Windows,
//! where that GPU stands; elsewhere one ignored test says so.
//!
//! The driver is reached by the API of the driver rather than by a crate: the entry points
//! are declared here and read out of the installed driver library. A `cudarc`
//! dev-dependency would buy nothing over the declarations and would have to be
//! fetched, and the C++ host of `research/cuda/gpu1/gpu1.cu` cannot stand in for
//! a test of the crate, because the host checks against a C++ `std::sort` rather than
//! against the Rust reference sort the checks use.

/// The checks of the GPU kernels, and the driver API that loads a kernel through.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "the GPU driver API is a C library, and a call of it is unsafe"
)]
mod gpu {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::path::Path;
    use std::ptr::{from_mut, null, null_mut};

    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, agree, drawn, expected};

    /// `ARRAYS` is the number of arrays one check puts in front of a kernel. The trials of
    /// `research/cuda` timed a batch of that order, and a batch of that width covers every
    /// block of a launch of the widest case.
    const ARRAYS: usize = 100_000;

    /// The threads of one block, the block size of the trials of
    /// `research/cuda/gpu1/gpu1.cu`. The kernel reads `blockDim.x` rather than a
    /// constant, so any block size that is a multiple of the threads of one array
    /// answers the same.
    const BLOCK: u32 = 256;

    // The two calls that reach the installed driver: the library of the driver is loaded by
    // name and the entry points of the driver are read out of the handle. Nothing of the
    // driver is fixed at link time, which is what lets the binary build and run where no
    // CUDA driver stands at all.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(
            library: *mut c_void,
            name: *const c_char,
        ) -> Option<unsafe extern "system" fn()>;
    }

    /// `driver!` writes [`Driver`], the driver of the GPU read out of the driver library: one
    /// field per entry point, with the name and the arguments that the driver API gives the
    /// entry point. Every entry point answers with a result code.
    macro_rules! driver {
        ($($field:ident $name:literal ($($argument:ty),*);)*) => {
            struct Driver {
                $($field: unsafe extern "system" fn($($argument),*) -> i32,)*
            }

            impl Driver {
                /// `bound` reads every entry point out of `library`.
                fn bound(library: *mut c_void) -> Result<Driver, String> {
                    Ok(Driver { $($field: bind(library, $name)?,)* })
                }
            }
        };
    }

    // An `i32` names a GPU of the machine, a `u64` is an address in the memory of the device,
    // and a `*mut c_void` is a context, a module or a kernel of the driver.
    driver! {
        init "cuInit" (u32);
        device_get "cuDeviceGet" (*mut i32, i32);
        ctx_retain "cuDevicePrimaryCtxRetain" (*mut *mut c_void, i32);
        ctx_set_current "cuCtxSetCurrent" (*mut c_void);
        module_load "cuModuleLoadData" (*mut *mut c_void, *const c_char);
        module_function "cuModuleGetFunction" (*mut *mut c_void, *mut c_void, *const c_char);
        mem_alloc "cuMemAlloc_v2" (*mut u64, usize);
        mem_free "cuMemFree_v2" (u64);
        copy_to "cuMemcpyHtoD_v2" (u64, *const c_void, usize);
        copy_from "cuMemcpyDtoH_v2" (*mut c_void, u64, usize);
        launch "cuLaunchKernel" (
            *mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void,
            *mut *mut c_void
        );
        sync "cuCtxSynchronize" ();
        module_unload "cuModuleUnload" (*mut c_void);
        error_string "cuGetErrorString" (i32, *mut *const c_char);
    }

    impl Driver {
        /// `open` loads the driver library, asks the driver for one context and makes the context
        /// current for the thread. The two library names are the two the installed driver answers
        /// to; where neither loads, no driver is installed, which the checks report rather than
        /// fail on.
        fn open() -> Result<Driver, String> {
            let library = [c"nvidia.dll", c"nvcuda.dll"]
                .into_iter()
                // SAFETY: the name is a NUL-terminated ASCII string that lives
                // until the call returns, which is what LoadLibraryA asks for.
                .map(|name| unsafe { LoadLibraryA(name.as_ptr()) })
                .find(|handle| !handle.is_null())
                .ok_or("no CUDA driver: neither nvidia.dll nor nvcuda.dll loads")?;
            let driver = Driver::bound(library)?;
            let (mut device, mut context) = (0, null_mut());
            // SAFETY: the flag is one of the two the driver documents, and no other thread of the
            // test uses the driver. The addresses belong to values the driver may write, 0 is a
            // device the driver names whenever the driver names any, and each call takes what the
            // call before handed back.
            unsafe {
                driver.check("cuInit", (driver.init)(0))?;
                driver.check("cuDeviceGet", (driver.device_get)(&mut device, 0))?;
                let retained = (driver.ctx_retain)(&mut context, device);
                driver.check("cuDevicePrimaryCtxRetain", retained)?;
                driver.check("cuCtxSetCurrent", (driver.ctx_set_current)(context))?;
            }
            Ok(driver)
        }

        /// `kernel` compiles `ptx` for the GPU and returns the kernel `symbol` of the PTX text.
        /// `cargo xtask gen` gives each case the symbol as the name.
        fn kernel(&self, ptx: &str, symbol: &str) -> Result<Kernel<'_>, String> {
            let (image, name) = (nul(ptx), nul(symbol));
            let mut kernel = Kernel {
                driver: self,
                module: null_mut(),
                function: null_mut(),
            };
            // SAFETY: the image and the name are NUL-terminated texts which outlive the
            // calls, and the addresses belong to a module and a function the driver may
            // write. The second call takes the module that the first call loaded.
            unsafe {
                let loaded = (self.module_load)(&mut kernel.module, image.as_ptr());
                self.check("cuModuleLoadData", loaded)?;
                let found =
                    (self.module_function)(&mut kernel.function, kernel.module, name.as_ptr());
                self.check("cuModuleGetFunction", found)?;
            }
            Ok(kernel)
        }

        /// `check` turns what a call answered into an error with the driver's own
        /// words beside the name of the call.
        fn check(&self, what: &str, answered: i32) -> Result<(), String> {
            if answered == 0 {
                return Ok(());
            }
            let mut text = null();
            // SAFETY: the address is that of a pointer the driver fills with a
            // string the driver owns, and the code is one the driver gave. The string is
            // NUL-terminated and the driver holds the string for the life of the process.
            let words = unsafe {
                if (self.error_string)(answered, &mut text) != 0 || text.is_null() {
                    return Err(format!("{what} answered {answered}"));
                }
                CStr::from_ptr(text).to_string_lossy()
            };
            Err(format!("{what} answered {answered}: {words}"))
        }
    }

    /// `Kernel` is one kernel of the family, compiled by the driver and ready to launch. The
    /// module of the kernel goes when the kernel goes.
    struct Kernel<'a> {
        driver: &'a Driver,
        module: *mut c_void,
        function: *mut c_void,
    }

    impl Drop for Kernel<'_> {
        fn drop(&mut self) {
            if !self.module.is_null() {
                // SAFETY: the driver gave the handle of the module when `Driver::kernel` loaded the
                // module, and no launch of the module is in flight, because a synchronise follows
                // every launch before a drop can run.
                let _ = unsafe { (self.driver.module_unload)(self.module) };
            }
        }
    }

    impl Kernel<'_> {
        /// `sorted` sorts `batch` in place on the GPU: the batch goes to the
        /// device, one launch runs the kernel over the batch, and the answer comes back.
        ///
        /// The parameters are the six that `docs/research-cuda-route.md` records
        /// for a `gpu.func` of an unranked memref and a count: the five fields of
        /// the memref descriptor, of which the kernel reads the aligned address
        /// alone, and the count of arrays as an `i32`.
        fn sorted<T>(&self, batch: &mut [T], arrays: usize, threads: usize) -> Result<(), String> {
            let driver = self.driver;
            let bytes = size_of_val(batch);
            let mut count = i32::try_from(arrays).expect("a kernel counts the arrays");
            let blocks = (arrays * threads).div_ceil(BLOCK as usize);
            let blocks = u32::try_from(blocks).expect("a launch counts the blocks");
            let mut base = 0;
            // SAFETY: the address is that of a value the driver may write.
            let answered = unsafe { (driver.mem_alloc)(&mut base, bytes) };
            driver.check("cuMemAlloc_v2", answered)?;
            let mut descriptor = [base, base, 0, bytes as u64, 1];
            let mut params: Vec<*mut c_void> = descriptor
                .iter_mut()
                .map(|field| from_mut(field).cast())
                .collect();
            params.push(from_mut(&mut count).cast());
            // SAFETY: the two copies move the bytes of the batch, for which the allocation
            // made room. The keys are plain numbers, and the kernel and the host run on one
            // machine, of one endianness. The function is a kernel the driver compiled, the
            // grid and the block are the launch the batch needs, and the parameters point at
            // the six values above, which live until the launch returns. The copy back waits for
            // the launch, and nothing uses the memory after the call that frees the memory.
            unsafe {
                let copied = (driver.copy_to)(base, batch.as_ptr().cast(), bytes);
                driver.check("cuMemcpyHtoD_v2", copied)?;
                let launched = (driver.launch)(
                    self.function,
                    blocks,
                    1,
                    1,
                    BLOCK,
                    1,
                    1,
                    0,
                    null_mut(),
                    params.as_mut_ptr(),
                    null_mut(),
                );
                driver.check("cuLaunchKernel", launched)?;
                driver.check("cuCtxSynchronize", (driver.sync)())?;
                let copied = (driver.copy_from)(batch.as_mut_ptr().cast(), base, bytes);
                driver.check("cuMemcpyDtoH_v2", copied)?;
                let _ = (driver.mem_free)(base);
            }
            Ok(())
        }
    }

    /// `bind` reads the entry point `name` out of the driver library, with the
    /// type that [`driver!`] declares.
    fn bind<T>(library: *mut c_void, name: &str) -> Result<T, String> {
        let asked = nul(name);
        // SAFETY: the library is a handle that LoadLibraryA gave back, and the name
        // is a NUL-terminated ASCII string the call reads before the call returns.
        let entry = unsafe { GetProcAddress(library, asked.as_ptr()) }
            .ok_or_else(|| format!("the CUDA driver holds no {name}"))?;
        // SAFETY: T is the type of the entry point that `name` names, a pointer to a
        // function, and the address names that function of the driver.
        Ok(unsafe { std::mem::transmute_copy(&entry) })
    }

    /// `nul` returns `text` as the C string the driver asks for. A text with an
    /// interior NUL is the caller's own mistake rather than the driver's.
    fn nul(text: &str) -> CString {
        CString::new(text).expect("no kernel name, entry point or PTX text holds a NUL")
    }

    /// `text` reads the PTX of the kernel `symbol`, which `cargo xtask gen` wrote.
    fn text(symbol: &str) -> String {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../generated/ptx")
            .join(format!("{symbol}.ptx"));
        std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("{}: {e}; run cargo xtask gen", file.display()))
    }

    /// `check` runs one kernel over a batch of [`ARRAYS`] arrays of `length` keys of every shape
    /// and compares every answer with the reference sort of the same input. All equal and the
    /// two orders of the keys are the inputs a sorting network is likeliest to get wrong. The
    /// error is the first array that disagrees, with the shape of the batch and the seed.
    fn check<T: Element>(
        ptx: &str,
        symbol: &str,
        length: usize,
        threads: usize,
        order: Order,
    ) -> Result<(), String> {
        let driver = Driver::open()?;
        let kernel = driver.kernel(ptx, symbol)?;
        let mut rng = Rng::new(SEED);
        for pattern in ["random", "all equal", "sorted", "reversed"] {
            // A new draw fills each array, so a batch holds as many different arrays.
            let source: Vec<T> = (0..ARRAYS)
                .flat_map(|_| match pattern {
                    "random" => drawn(&mut rng, length, T::random),
                    "all equal" => vec![T::random(&mut rng); length],
                    "sorted" => expected(&drawn(&mut rng, length, T::random), Order::Ascending),
                    _ => expected(&drawn(&mut rng, length, T::random), Order::Descending),
                })
                .collect();
            let mut answer = source.clone();
            kernel.sorted(&mut answer, ARRAYS, threads)?;
            for (got, array) in answer.chunks(length).zip(source.chunks(length)) {
                if !agree(got, &expected(array, order)) {
                    return Err(format!(
                        "{symbol} left {got:?} where the {length} keys of a {pattern} batch \
                         belong, in {order:?} order; the seed was {SEED}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// `wrong_selects` returns `ptx` with the two values of every `selp` exchanged,
    /// which hands every compare of the kernel the opposite result: the end the compare should
    /// keep goes behind the end the exchanged values keep in front. The count of exchanges
    /// comes back beside the text, so a caller can tell a kernel that fails the check from a
    /// kernel the function never changed.
    fn wrong_selects(ptx: &str) -> (String, usize) {
        let mut exchanges = 0;
        let lines = ptx.lines().map(|line| {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            // The tokens of an instruction carry their own commas, so the two values exchange
            // whole.
            if let [
                selp @ ("selp.b32" | "selp.b64"),
                kept,
                front,
                behind,
                predicate,
            ] = tokens[..]
            {
                exchanges += 1;
                format!("\t{selp} {kept} {behind} {front} {predicate}\n")
            } else {
                format!("{line}\n")
            }
        });
        (lines.collect(), exchanges)
    }

    /// `gpu_kernels!` makes one ignored test per kernel of the family, as the list
    /// `cargo xtask gen` writes names the kernel: the symbol of the kernel, the type of the keys,
    /// the keys of one array, the threads that hold one array, and the order of the kernel.
    macro_rules! gpu_kernels {
        ($($symbol:ident, $keys:ty, $length:literal, $threads:literal, $order:ident;)*) => {$(
            #[test]
            #[ignore = "sorts 100000 arrays on the GPU of design decision D12"]
            fn $symbol() {
                let symbol = stringify!($symbol);
                let order = match stringify!($order) {
                    "ascending" => Order::Ascending,
                    "descending" => Order::Descending,
                    other => unreachable!("{other} is no order of a kernel"),
                };
                check::<$keys>(&text(symbol), symbol, $length, $threads, order)
                    .unwrap_or_else(|why| panic!("{symbol}: {why}"));
            }
        )*};
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/gpu_functions.rs"
    ));

    /// A kernel that takes the wrong end of every compare fails the check. The test proves that
    /// the checks above read the answers of a kernel: a kernel that sorted nothing at all would
    /// pass a check that only asked whether the batch came back.
    #[test]
    #[ignore = "sorts 100000 arrays on the GPU of design decision D12"]
    fn a_kernel_that_keeps_the_wrong_end_of_every_compare_fails_the_check() {
        let symbol = "sortnet_gpu_sort_u32_32_asc_sm75_v0_1";
        let original = text(symbol);
        let (wrong, exchanges) = wrong_selects(&original);
        assert!(
            exchanges > 0,
            "{symbol} holds no compare to get wrong, so this proves nothing",
        );
        assert_ne!(
            wrong, original,
            "exchanging the two values of a compare changed nothing"
        );
        let why = check::<u32>(&wrong, symbol, 32, 2, Order::Ascending)
            .expect_err("a kernel that keeps the wrong end of every compare does not sort");
        // A machine without a driver fails too, and says nothing about the kernel.
        assert!(why.contains("where the 32 keys of a"), "{symbol}: {why}");
        eprintln!("the check caught the wrong kernel, which exchanged {exchanges} compares: {why}");
    }
}

/// The GPU of design decision D12 is reached from Windows alone, so
/// elsewhere the checks remain written, counted, and not run.
#[cfg(not(windows))]
#[test]
#[ignore = "the GPU of design decision D12 is reached from Windows alone"]
fn the_gpu_kernels_are_checked_on_the_pc_that_holds_the_gpu() {}
