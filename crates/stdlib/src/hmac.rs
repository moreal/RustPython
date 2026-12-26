pub(crate) use _hmac::module_def;

#[pymodule]
mod _hmac {
    use crate::hashlib::_hashlib::{HmacCtx, HmacUpdateArgs};
    use crate::vm::{
        AsObject, Py, PyObject, PyObjectRef, PyPayload, PyResult, TryFromObject, VirtualMachine,
        builtins::{PyBytes, PyStr, PyStrRef, PyValueError},
        class::StaticType,
        function::{ArgBytesLike, OptionalArg},
        types::Constructor,
    };
    use rustpython_common::hashlib as backend;

    #[pyattr]
    const _GIL_MINSIZE: usize = 2048;

    #[pyattr]
    #[pyexception(name = "UnknownHashError", base = PyValueError, impl)]
    #[derive(Debug)]
    #[repr(transparent)]
    pub(crate) struct UnknownHashError(PyValueError);

    #[derive(Clone)]
    struct HashInfo {
        name: String,
        block_size: usize,
        digest_size: usize,
    }

    impl HashInfo {
        fn from_name(name: &str) -> Option<Self> {
            let hashlib_name = match name {
                "sha2_224" => "sha224",
                "sha2_256" => "sha256",
                "sha2_384" => "sha384",
                "sha2_512" => "sha512",
                "blake2s_32" => "blake2s",
                "blake2b_32" => "blake2b",
                _ => name,
            };
            Some(Self {
                name: hashlib_name.to_owned(),
                block_size: backend::digest_block_size(hashlib_name)?,
                digest_size: backend::digest_output_size(hashlib_name)?,
            })
        }

        fn from_digestmod(digestmod: &PyObject, vm: &VirtualMachine) -> PyResult<Self> {
            if let Some(name) = digestmod.downcast_ref::<PyStr>()
                && let Some(hash) = Self::from_name(&name.try_as_utf8(vm)?.as_str().to_lowercase())
            {
                return Ok(hash);
            }
            Err(vm.new_exception_msg(
                UnknownHashError::static_type().to_owned(),
                format!("unsupported hash algorithm {}", digestmod.str(vm)?).into(),
            ))
        }
    }

    fn check_length(buffer: &ArgBytesLike, role: &str, vm: &VirtualMachine) -> PyResult<()> {
        if u32::try_from(buffer.len()).is_err() {
            return Err(vm.new_overflow_error(format!("{role} length exceeds {}", u32::MAX)));
        }
        Ok(())
    }

    #[pyattr]
    #[pyclass(module = "_hmac", name = "HMAC")]
    #[derive(PyPayload)]
    struct PyHmac {
        hash: HashInfo,
        ctx: HmacCtx,
    }

    impl core::fmt::Debug for PyHmac {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "HMAC {}", self.hash.name)
        }
    }

    #[pyclass(flags(DISALLOW_INSTANTIATION, IMMUTABLETYPE))]
    impl PyHmac {
        fn with_key(hash: HashInfo, key: &ArgBytesLike, vm: &VirtualMachine) -> PyResult<Self> {
            check_length(key, "key", vm)?;
            let ctx = key
                .with_ref(|key| HmacCtx::new(&hash.name, key))
                .expect("known hash name");
            Ok(Self { hash, ctx })
        }

        #[pymethod]
        fn __repr__(zelf: &PyObject, vm: &VirtualMachine) -> PyResult<PyStrRef> {
            let hmac = zelf
                .downcast_ref::<Self>()
                .ok_or_else(|| vm.new_type_error("unexpected payload for __repr__"))?;
            Ok(vm.ctx.new_str(format!(
                "<{} HMAC object @ {:#x}>",
                hmac.hash.name,
                zelf.get_id()
            )))
        }

        #[pygetset]
        fn name(zelf: &Py<Self>) -> String {
            format!("hmac-{}", zelf.hash.name)
        }

        #[pygetset]
        fn block_size(zelf: &Py<Self>) -> usize {
            zelf.hash.block_size
        }

        #[pygetset]
        fn digest_size(zelf: &Py<Self>) -> usize {
            zelf.hash.digest_size
        }

        #[pymethod]
        fn update(zelf: &Py<Self>, args: HmacUpdateArgs) {
            args.msg.with_ref(|msg| zelf.ctx.update(msg));
        }

        #[pymethod]
        fn digest(zelf: &Py<Self>) -> PyBytes {
            zelf.ctx.digest().into()
        }

        #[pymethod]
        fn hexdigest(zelf: &Py<Self>) -> String {
            hex::encode(zelf.ctx.digest())
        }

        #[pymethod]
        fn copy(zelf: &Py<Self>) -> Self {
            Self {
                hash: zelf.hash.clone(),
                ctx: zelf.ctx.copy(),
            }
        }
    }

    #[derive(FromArgs)]
    struct NewArgs {
        #[pyarg(any)]
        key: PyObjectRef,
        #[pyarg(any, optional, py_default = "None")]
        msg: Option<PyObjectRef>,
        #[pyarg(any, optional, py_default = "None")]
        digestmod: OptionalArg<PyObjectRef>,
    }

    #[pyfunction]
    fn new(args: NewArgs, vm: &VirtualMachine) -> PyResult<PyHmac> {
        let digestmod = args
            .digestmod
            .into_option()
            .ok_or_else(|| vm.new_type_error("new() missing 1 required argument 'digestmod'"))?;
        let hash = HashInfo::from_digestmod(&digestmod, vm)?;
        let hmac = PyHmac::with_key(hash, &ArgBytesLike::try_from_object(vm, args.key)?, vm)?;
        if let Some(msg) = args.msg {
            ArgBytesLike::try_from_object(vm, msg)?.with_ref(|msg| hmac.ctx.update(msg));
        }
        Ok(hmac)
    }

    #[derive(FromArgs)]
    struct ComputeDigestArgs {
        #[pyarg(any)]
        key: PyObjectRef,
        #[pyarg(any)]
        msg: PyObjectRef,
        #[pyarg(any)]
        digest: PyObjectRef,
    }

    #[pyfunction]
    fn compute_digest(args: ComputeDigestArgs, vm: &VirtualMachine) -> PyResult<PyBytes> {
        let hash = HashInfo::from_digestmod(&args.digest, vm)?;
        compute_hmac(hash, args.key, args.msg, vm)
    }

    #[pyfunction]
    fn compute_md5(key: PyObjectRef, msg: PyObjectRef, vm: &VirtualMachine) -> PyResult<PyBytes> {
        compute_named_hmac("md5", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha1(key: PyObjectRef, msg: PyObjectRef, vm: &VirtualMachine) -> PyResult<PyBytes> {
        compute_named_hmac("sha1", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha224(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha224", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha256(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha256", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha384(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha384", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha512(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha512", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha3_224(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha3_224", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha3_256(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha3_256", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha3_384(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha3_384", key, msg, vm)
    }

    #[pyfunction]
    fn compute_sha3_512(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("sha3_512", key, msg, vm)
    }

    #[pyfunction]
    fn compute_blake2s_32(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("blake2s", key, msg, vm)
    }

    #[pyfunction]
    fn compute_blake2b_32(
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        compute_named_hmac("blake2b", key, msg, vm)
    }

    fn compute_named_hmac(
        name: &str,
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        let hash = HashInfo::from_name(name).expect("known hash name");
        compute_hmac(hash, key, msg, vm)
    }

    fn compute_hmac(
        hash: HashInfo,
        key: PyObjectRef,
        msg: PyObjectRef,
        vm: &VirtualMachine,
    ) -> PyResult<PyBytes> {
        let hmac = PyHmac::with_key(hash, &ArgBytesLike::try_from_object(vm, key)?, vm)?;
        let msg = ArgBytesLike::try_from_object(vm, msg)?;
        check_length(&msg, "message", vm)?;
        msg.with_ref(|msg| hmac.ctx.update(msg));
        Ok(hmac.ctx.digest().into())
    }
}
