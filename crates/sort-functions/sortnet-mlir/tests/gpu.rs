//! The GPU kernels of design decision D11, checked on the GPU of design decision D12.
//!
//! `cargo xtask gen` writes one PTX file per case the pass `--sortnet-to-gpu`
//! answers (`xtask/src/gpu.rs`). This file runs each of them: it loads the PTX
//! through the CUDA driver API, sorts [`ARRAYS`] arrays of random, all-equal,
//! sorted and reversed keys in place, and compares every answer with the
//! reference sort of `sortnet_testkit` for the same input. Host and kernel agree
//! on the launch by construction: `threads` neighbouring threads hold one array
//! (`docs/gpu-lowering.md`), so a batch needs `arrays * threads` threads, of
//! [`BLOCK`] to a block.
//!
//! The checks are `#[ignore]`d, because a machine without the GPU of design
//! decision D12 must still run the whole suite: a GTX 1630 is the only GPU this
//! project measures on, and most machines hold none. Run them
//! with `cargo test --workspace -- --ignored`. The file is written for Windows,
//! where that GPU stands; elsewhere one ignored test says so.
//!
//! The driver is reached by its own API rather than by a crate: the entry points
//! are declared here and read out of the installed driver library. A `cudarc`
//! dev-dependency would buy nothing over those declarations and would have to be
//! fetched, and the C++ host of `research/cuda/gpu1/gpu1.cu` cannot stand in for
//! a test of this crate, because it checks against a C++ `std::sort` rather than
//! against the Rust reference sort these checks use.

/// The checks of the GPU kernels, and the driver API that loads a kernel through.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "the GPU driver API is a C library, and a call of it is unsafe"
)]
mod gpu {
    use std::ffi::{CString, c_char, c_void};
    use std::mem::size_of_val;
    use std::path::Path;

    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, expected};

    /// The arrays one check puts in front of a kernel. The trials of
    /// `research/cuda` timed a batch of this order, and a batch this wide covers
    /// every block of a launch of the widest case.
    const ARRAYS: usize = 100_000;

    /// The threads of one block, the block size of the trials of
    /// `research/cuda/gpu1/gpu1.cu`. The kernel reads `blockDim.x` rather than a
    /// constant, so any block size that is a multiple of the threads of one array
    /// answers the same.
    const BLOCK: u32 = 256;

    /// The shapes of a batch that a check sorts. All equal and the two orders of
    /// the keys are the inputs a sorting network is likeliest to get wrong.
    const PATTERNS: [Pattern; 4] = [
        Pattern::Random,
        Pattern::Equal,
        Pattern::Sorted,
        Pattern::Reversed,
    ];

    /// One shape of a batch.
    #[derive(Clone, Copy)]
    enum Pattern {
        /// Every key is a draw of its own.
        Random,
        /// Every key of the batch is one draw.
        Equal,
        /// Each array is already in ascending order.
        Sorted,
        /// Each array is in descending order.
        Reversed,
    }

    impl Pattern {
        /// `word` returns how the message of a failed check names the shape.
        fn word(self) -> &'static str {
            match self {
                Pattern::Random => "random",
                Pattern::Equal => "all equal",
                Pattern::Sorted => "sorted",
                Pattern::Reversed => "reversed",
            }
        }
    }

    /// What a driver call answers with.
    type CUresult = i32;
    /// A GPU of the machine, counted from zero.
    type CUdevice = i32;
    /// An address in the memory of the device.
    type CUdeviceptr = u64;
    /// A context of the driver, which owns the memory and the modules of a thread.
    type CUcontext = *mut c_void;
    /// A module the driver built from an image.
    type CUmodule = *mut c_void;
    /// One kernel of such a module, which is what a launch names.
    type CUfunction = *mut c_void;

    // The two calls that reach the installed driver: its library is loaded by
    // name and its entry points are read out of the handle. Nothing of the driver
    // is fixed at link time, which is what lets this binary build and run where no
    // CUDA driver stands at all.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(
            library: *mut c_void,
            name: *const c_char,
        ) -> Option<unsafe extern "system" fn()>;
    }

    type Init = unsafe extern "system" fn(u32) -> CUresult;
    type DeviceGet = unsafe extern "system" fn(*mut CUdevice, CUdevice) -> CUresult;
    type CtxRetain = unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult;
    type CtxSetCurrent = unsafe extern "system" fn(CUcontext) -> CUresult;
    type ModuleLoadData = unsafe extern "system" fn(*mut CUmodule, *const c_char) -> CUresult;
    type ModuleGetFunction =
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
    type MemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
    type MemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
    type CopyHostToDevice =
        unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    type CopyDeviceToHost = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
    type LaunchKernel = unsafe extern "system" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult;
    type CtxSync = unsafe extern "system" fn() -> CUresult;
    type ModuleUnload = unsafe extern "system" fn(CUmodule) -> CUresult;
    type GetErrorString = unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult;

    /// The driver of the GPU, read out of the driver library. The names are the
    /// driver's own, and [`Driver::open`] says what each one is for.
    struct Driver {
        /// The call that makes the driver answer at all.
        init: Init,
        /// The GPU to run on.
        device_get: DeviceGet,
        /// The context that owns the memory of that GPU.
        ctx_retain: CtxRetain,
        /// The thread that launches, which has to hold the context.
        ctx_set_current: CtxSetCurrent,
        /// The PTX text becomes a module, which the driver compiles for the GPU.
        module_load: ModuleLoadData,
        /// One kernel of that module, named as the generator named it.
        module_function: ModuleGetFunction,
        /// The batch lives in memory the device owns.
        mem_alloc: MemAlloc,
        mem_free: MemFree,
        copy_to: CopyHostToDevice,
        copy_from: CopyDeviceToHost,
        launch: LaunchKernel,
        sync: CtxSync,
        module_unload: ModuleUnload,
        /// The words the driver has for a call that failed.
        error_string: GetErrorString,
    }

    impl Driver {
        /// `open` loads the driver library, asks the driver for one context and
        /// points this thread at it. The two library names are the two the
        /// installed driver answers to; where neither loads, no driver is
        /// installed, which the checks report rather than fail on.
        fn open() -> Result<Driver, String> {
            let library = ["nvidia.dll", "nvcuda.dll"]
                .into_iter()
                .map(|name| {
                    let name = nul(name);
                    // SAFETY: the name is a NUL-terminated ASCII string that lives
                    // until the call returns, which is what LoadLibraryA asks for.
                    unsafe { LoadLibraryA(name.as_ptr()) }
                })
                .find(|handle| !handle.is_null())
                .ok_or("no CUDA driver: neither nvidia.dll nor nvcuda.dll loads")?;
            let driver = Driver {
                init: bind(library, "cuInit")?,
                device_get: bind(library, "cuDeviceGet")?,
                ctx_retain: bind(library, "cuDevicePrimaryCtxRetain")?,
                ctx_set_current: bind(library, "cuCtxSetCurrent")?,
                module_load: bind(library, "cuModuleLoadData")?,
                module_function: bind(library, "cuModuleGetFunction")?,
                mem_alloc: bind(library, "cuMemAlloc_v2")?,
                mem_free: bind(library, "cuMemFree_v2")?,
                copy_to: bind(library, "cuMemcpyHtoD_v2")?,
                copy_from: bind(library, "cuMemcpyDtoH_v2")?,
                launch: bind(library, "cuLaunchKernel")?,
                sync: bind(library, "cuCtxSynchronize")?,
                module_unload: bind(library, "cuModuleUnload")?,
                error_string: bind(library, "cuGetErrorString")?,
            };
            // SAFETY: the flag is one of the two the driver documents, and no
            // other thread of this test uses the driver.
            driver.check("cuInit", unsafe { (driver.init)(0) })?;
            let mut device: CUdevice = 0;
            // SAFETY: the address is that of an int the driver may write, and 0 is
            // a device the driver names whenever it names any.
            driver.check("cuDeviceGet", unsafe {
                (driver.device_get)(&mut device, device)
            })?;
            let mut context: CUcontext = std::ptr::null_mut();
            // SAFETY: the address is that of a context the driver fills, and the
            // device is the one asked for above.
            driver.check("cuDevicePrimaryCtxRetain", unsafe {
                (driver.ctx_retain)(&mut context, device)
            })?;
            // SAFETY: the context is the one the driver handed back just above.
            driver.check("cuCtxSetCurrent", unsafe {
                (driver.ctx_set_current)(context)
            })?;
            Ok(driver)
        }

        /// `kernel` compiles `ptx` for the GPU and returns the kernel `symbol` of
        /// it, which is the name `cargo xtask gen` gave the case.
        fn kernel(&self, ptx: &str, symbol: &str) -> Result<Kernel<'_>, String> {
            let image = nul(ptx);
            let name = nul(symbol);
            let mut module: CUmodule = std::ptr::null_mut();
            // SAFETY: the image is a NUL-terminated PTX text which outlives the
            // call, and the address is that of a module the driver may write.
            self.check("cuModuleLoadData", unsafe {
                (self.module_load)(&mut module, image.as_ptr())
            })?;
            let mut function: CUfunction = std::ptr::null_mut();
            // SAFETY: the module is the one loaded just above, the address is that
            // of a function the driver may write, and the name is a NUL-terminated
            // string the driver reads before it returns.
            let answered = unsafe { (self.module_function)(&mut function, module, name.as_ptr()) };
            if let Err(why) = self.check("cuModuleGetFunction", answered) {
                // SAFETY: the module is the one loaded above, and this is the only
                // way out that leaves no module behind.
                let _ = unsafe { (self.module_unload)(module) };
                return Err(why);
            }
            Ok(Kernel {
                driver: self,
                module,
                function,
            })
        }

        /// `check` turns what a call answered into an error with the driver's own
        /// words beside the name of the call.
        fn check(&self, what: &str, answered: CUresult) -> Result<(), String> {
            if answered == 0 {
                return Ok(());
            }
            let mut text = std::ptr::null();
            // SAFETY: the address is that of a pointer the driver fills with a
            // string the driver owns, and the code is one the driver gave.
            if unsafe { (self.error_string)(answered, &mut text) } != 0 || text.is_null() {
                return Err(format!("{what} answered {answered}"));
            }
            // SAFETY: the string is the one the driver wrote just above: it is
            // NUL-terminated and the driver holds it for the life of the process.
            let words = unsafe { std::ffi::CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned();
            Err(format!("{what} answered {answered}: {words}"))
        }
    }

    /// One kernel of the family, compiled by the driver and ready to launch. The
    /// module it came from goes when this goes.
    struct Kernel<'a> {
        driver: &'a Driver,
        module: CUmodule,
        function: CUfunction,
    }

    impl Drop for Kernel<'_> {
        fn drop(&mut self) {
            // SAFETY: the module is the one this kernel was read out of, and no
            // launch of it is in flight, because every launch is followed by a
            // synchronise before this can run.
            let _ = unsafe { (self.driver.module_unload)(self.module) };
        }
    }

    impl Kernel<'_> {
        /// `sorted` sorts `batch` in place on the GPU: the batch goes to the
        /// device, one launch runs the kernel over it, and the answer comes back.
        ///
        /// The parameters are the six that `docs/research-cuda-route.md` records
        /// for a `gpu.func` of an unranked memref and a count: the five fields of
        /// the memref descriptor, of which the kernel reads the aligned address
        /// alone, and the count of arrays as an `i32`.
        fn sorted<T>(&self, batch: &mut [T], arrays: usize, threads: usize) -> Result<(), String> {
            let mut count = i32::try_from(arrays)
                .map_err(|_| format!("{arrays} arrays is past what a kernel counts"))?;
            let base = self.alloc(size_of_val(batch))?;
            self.copy_to_device(base, batch)?;
            let mut descriptor = [
                base,
                base,
                0,
                u64::try_from(size_of_val(batch))
                    .expect("a batch holds fewer bytes than a u64 counts"),
                1,
            ];
            let mut params: Vec<*mut c_void> = descriptor
                .iter_mut()
                .map(|field| std::ptr::from_mut(field).cast::<c_void>())
                .collect();
            params.push(std::ptr::from_mut(&mut count).cast::<c_void>());
            let blocks = (arrays * threads).div_ceil(BLOCK as usize);
            // SAFETY: the function is a kernel the driver compiled, the grid and
            // the block are the launch this batch needs, and the parameters point
            // at the six values above, which live until this call returns.
            self.driver.check("cuLaunchKernel", unsafe {
                (self.driver.launch)(
                    self.function,
                    u32::try_from(blocks).expect("a batch needs fewer blocks than a u32 counts"),
                    1,
                    1,
                    BLOCK,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })?;
            // SAFETY: no other thread of the check holds this context, and no
            // launch of this kernel is in flight except the one above, which the
            // driver has already been asked to wait for.
            let answered = unsafe { (self.driver.sync)() };
            self.driver.check("cuCtxSynchronize", answered)?;
            self.copy_from_device(base, batch)?;
            // SAFETY: the address is the one cuMemAlloc_v2 gave back for this run.
            let _ = unsafe { (self.driver.mem_free)(base) };
            Ok(())
        }

        /// `alloc` takes `bytes` of the memory of the device.
        fn alloc(&self, bytes: usize) -> Result<CUdeviceptr, String> {
            let mut base: CUdeviceptr = 0;
            // SAFETY: both addresses are those of values the driver may write, and
            // the size is one the driver agrees to hold.
            self.driver.check("cuMemAlloc_v2", unsafe {
                (self.driver.mem_alloc)(&mut base, bytes)
            })?;
            Ok(base)
        }

        /// `copy_to_device` writes `values` into the memory of the device at `base`.
        /// The copy moves the bytes of the keys themselves: the kernel and this
        /// host run on one machine, of one endianness, and the keys of the family
        /// are plain integers.
        fn copy_to_device<T>(&self, base: CUdeviceptr, values: &[T]) -> Result<(), String> {
            // SAFETY: the two addresses cover the same number of bytes, which is
            // the number the allocation made room for, and `values` is a run of
            // plain integers whose bytes are the values the kernel reads.
            self.driver.check("cuMemcpyHtoD_v2", unsafe {
                (self.driver.copy_to)(base, values.as_ptr().cast::<c_void>(), size_of_val(values))
            })
        }

        /// `copy_from_device` reads back what the device holds at `base` into `values`.
        fn copy_from_device<T>(&self, base: CUdeviceptr, values: &mut [T]) -> Result<(), String> {
            // SAFETY: the two addresses cover the same number of bytes, and no
            // launch is still writing them, because the caller synchronised first.
            self.driver.check("cuMemcpyDtoH_v2", unsafe {
                (self.driver.copy_from)(
                    values.as_mut_ptr().cast::<c_void>(),
                    base,
                    size_of_val(values),
                )
            })
        }
    }

    /// `bind` reads the entry point `name` out of the driver library and types it
    /// as the driver API declares it. The caller names the type by the name it
    /// asks for, so one entry point keeps one spelling here and nowhere else.
    fn bind<T>(library: *mut c_void, name: &str) -> Result<T, String> {
        let asked = nul(name);
        // SAFETY: the library is a handle that LoadLibraryA gave back, and the name
        // is a NUL-terminated ASCII string the call reads before it returns.
        let entry = unsafe { GetProcAddress(library, asked.as_ptr()) }
            .ok_or_else(|| format!("the CUDA driver holds no {name}"))?;
        let address = entry as *const c_void;
        // SAFETY: T is the type of the entry point that `name` names, which the
        // table in [`Driver::open`] keeps in step with the driver API, and the
        // address names a function of the driver.
        Ok(unsafe { std::mem::transmute_copy(&address) })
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

    /// `batch` returns `arrays` arrays of `length` keys of `pattern`, drawn from
    /// `rng`, as the bytes of those keys. Each array is drawn on its own, so a
    /// batch of sorted arrays holds as many different arrays as one of random.
    fn batch<T: Element>(rng: &mut Rng, arrays: usize, length: usize, pattern: Pattern) -> Vec<T> {
        let mut keys = Vec::with_capacity(arrays * length);
        for _ in 0..arrays {
            let mut array: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
            match pattern {
                Pattern::Random => {}
                Pattern::Equal => {
                    let one = T::random(rng);
                    array.fill(one);
                }
                Pattern::Sorted => T::reference(&mut array),
                Pattern::Reversed => {
                    T::reference(&mut array);
                    array.reverse();
                }
            }
            keys.extend_from_slice(&array);
        }
        keys
    }

    /// `check` runs one kernel over four batches of [`ARRAYS`] arrays and compares
    /// every answer with the reference sort of the same input. It answers the
    /// first array that disagrees, naming the shape of its batch and the seed that
    /// drew it, which is what a rerun of the very same input needs.
    fn check<T: Element>(
        ptx: &str,
        symbol: &str,
        length: usize,
        threads: usize,
        order: Order,
    ) -> Result<(), String> {
        let driver = Driver::open()?;
        let kernel = driver.kernel(ptx, symbol)?;
        let drawn = SEED;
        let mut rng = Rng::new(drawn);
        for pattern in PATTERNS {
            let source = batch(&mut rng, ARRAYS, length, pattern);
            let mut answer = source.clone();
            kernel.sorted(&mut answer, ARRAYS, threads)?;
            for index in 0..ARRAYS {
                let from = index * length;
                let want = expected(&source[from..from + length], order);
                let got = &answer[from..from + length];
                if !got
                    .iter()
                    .zip(want.iter())
                    .all(|(got, want)| T::same(*got, *want))
                {
                    return Err(format!(
                        "{symbol} left {got:?} where the {} keys of a {} batch belong, in \
                         {order:?} order; the seed was {drawn}",
                        length,
                        pattern.word(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// `wrong_selects` returns `ptx` with the two values of every `selp` exchanged,
    /// which hands every compare of the kernel its opposite: the end it should
    /// keep behind the answer it now keeps in front. The count of exchanges comes
    /// back beside the text, so a caller can tell a kernel that fails the check
    /// from a kernel the function never changed.
    fn wrong_selects(ptx: &str) -> (String, usize) {
        let mut wrong = String::with_capacity(ptx.len());
        let mut exchanges = 0;
        for line in ptx.lines() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            match tokens.as_slice() {
                [selp, kept, front, behind, predicate]
                    if *selp == "selp.b32" || *selp == "selp.b64" =>
                {
                    // The tokens of an instruction carry their own commas, so the
                    // two values exchange whole.
                    wrong.push_str(&format!("\t{selp} {kept} {behind} {front} {predicate}\n"));
                    exchanges += 1;
                }
                _ => {
                    wrong.push_str(line);
                    wrong.push('\n');
                }
            }
        }
        (wrong, exchanges)
    }

    /// `gpu_kernels!` makes one ignored test per kernel of the family, as the list
    /// `cargo xtask gen` writes names it: its symbol, the type of its keys, the
    /// keys of one array, the threads that hold one array, and its order.
    macro_rules! gpu_kernels {
        ($($symbol:ident, $keys:ty, $length:literal, $threads:literal, $order:ident;)*) => {$(
            #[test]
            #[ignore = "sorts 100000 arrays on the GPU of design decision D12"]
            fn $symbol() {
                let symbol = stringify!($symbol);
                check::<$keys>(&text(symbol), symbol, $length, $threads, order(stringify!($order)))
                    .unwrap_or_else(|why| panic!("{symbol}: {why}"));
            }
        )*};
    }

    /// `order` returns the order the generated list names for a kernel.
    fn order(word: &str) -> Order {
        match word {
            "ascending" => Order::Ascending,
            "descending" => Order::Descending,
            other => unreachable!("{other} is no order of a kernel"),
        }
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/gpu_functions.rs"
    ));

    /// A kernel that takes the wrong end of every compare fails the check. This is
    /// the proof that the checks above check something: a kernel that sorted
    /// nothing at all would pass a check that only asked whether the batch came
    /// back.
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
        eprintln!("the check caught the wrong kernel, which exchanged {exchanges} compares: {why}");
    }
}

/// The GPU of design decision D12 is reached from Windows alone, so
/// elsewhere these checks stay where they are: written, counted, and not run.
#[cfg(not(windows))]
#[test]
#[ignore = "the GPU of design decision D12 is reached from Windows alone"]
fn the_gpu_kernels_are_checked_on_the_pc_that_holds_the_gpu() {}
