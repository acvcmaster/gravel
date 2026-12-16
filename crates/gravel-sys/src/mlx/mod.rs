//! MLX (Apple's array framework, Metal on the Mac's GPU) through its C API, mlx-c, behind a safe API
//! (`docs/spec/macos.md`). macOS with the `mlx` feature only; `tools/macos/build-mlx.sh` builds the pinned library that
//! `build.rs` links.
//!
//! Every [`Array`] owns its handle and frees it on drop. Operations are lazy, as in MLX: they build a graph, and
//! [`Array::eval`] or [`eval`] runs it on the operation's [`Stream`]. A failure inside MLX is caught by an error handler
//! installed before the first call (MLX's default one ends the process) and returned as [`MlxError`].

mod ffi;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Once;

/// A failure inside MLX, with its message.
#[derive(Debug, thiserror::Error)]
pub enum MlxError {
    /// An MLX call failed.
    #[error("MLX: {0}")]
    Call(String),
    /// The arguments cannot describe an array.
    #[error("MLX array: {0}")]
    Shape(String),
}

/// What an MLX call returns.
pub type Result<T> = std::result::Result<T, MlxError>;

thread_local! {
    /// The message of the last failure on this thread.
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Keeps MLX's message for the caller instead of ending the process.
unsafe extern "C" fn keep_error(message: *const c_char, _data: *mut c_void) {
    let text = if message.is_null() {
        "an error without a message".to_owned()
    } else {
        // SAFETY: mlx-c passes a NUL-terminated string valid during this call.
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    };
    LAST_ERROR.with(|last| *last.borrow_mut() = Some(text));
}

/// Installs the error handler once, before any other call.
fn init() {
    /// Once per process.
    static INSTALL: Once = Once::new();
    // SAFETY: the handler is a function that lives forever; no data is passed, so there is nothing to free.
    INSTALL.call_once(|| unsafe {
        ffi::mlx_set_error_handler(keep_error, std::ptr::null_mut(), None);
    });
}

/// Turns a status of mlx-c into a result.
fn check(status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }

    let message = LAST_ERROR.with(|last| last.borrow_mut().take());
    Err(MlxError::Call(
        message.unwrap_or_else(|| format!("status {status}")),
    ))
}

/// The element types this crate creates and reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// `uint8`.
    U8,
    /// `uint32`.
    U32,
    /// `int32`.
    I32,
    /// `float16`.
    F16,
    /// `float32`.
    F32,
    /// `bfloat16`.
    Bf16,
}

impl Dtype {
    /// mlx-c's code (`mlx_dtype`).
    const fn code(self) -> c_int {
        match self {
            Self::U8 => 1,
            Self::U32 => 3,
            Self::I32 => 7,
            Self::F16 => 9,
            Self::F32 => 10,
            Self::Bf16 => 12,
        }
    }

    /// Bytes of one element.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
        }
    }

    /// The type of an mlx-c code, if it is one of these.
    fn from_code(code: c_int) -> Option<Self> {
        [
            Self::U8,
            Self::U32,
            Self::I32,
            Self::F16,
            Self::F32,
            Self::Bf16,
        ]
        .into_iter()
        .find(|dtype| dtype.code() == code)
    }
}

/// Where operations run: the GPU or the CPU, each MLX's default stream of that device.
pub struct Stream(ffi::mlx_stream);

// SAFETY: an MLX stream is a value (device and index) that MLX lets any thread use.
unsafe impl Send for Stream {}

impl Stream {
    /// The GPU's default stream.
    #[must_use]
    pub fn gpu() -> Self {
        init();
        // SAFETY: no arguments; the result is owned here and freed on drop.
        Self(unsafe { ffi::mlx_default_gpu_stream_new() })
    }

    /// The CPU's default stream.
    #[must_use]
    pub fn cpu() -> Self {
        init();
        // SAFETY: as above.
        Self(unsafe { ffi::mlx_default_cpu_stream_new() })
    }

    /// Waits until everything queued on this stream has run.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream is valid while `self` lives.
        check(unsafe { ffi::mlx_synchronize(self.0) })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: this value owns the handle and frees it once.
        unsafe { ffi::mlx_stream_free(self.0) };
    }
}

/// An MLX array.
pub struct Array(ffi::mlx_array);

// SAFETY: an MLX array is reference-counted and immutable once built; MLX allows using it from other threads.
unsafe impl Send for Array {}

/// Runs an mlx-c function that writes one array into its first argument.
fn produce(call: impl FnOnce(*mut ffi::mlx_array) -> c_int) -> Result<Array> {
    init();
    // SAFETY: an empty array to be overwritten; it is freed by the `Array` either way.
    let mut out = Array(unsafe { ffi::mlx_array_new() });
    check(call(&raw mut out.0))?;
    Ok(out)
}

/// An absent optional array, which mlx-c takes as a null handle.
const NONE: ffi::mlx_array = ffi::mlx_array {
    ctx: std::ptr::null_mut(),
};

impl Array {
    /// A new array holding a copy of `bytes`, read as `dtype` in the given shape.
    ///
    /// # Errors
    ///
    /// [`MlxError::Shape`] if the bytes are not exactly the shape's elements.
    pub fn from_bytes((bytes, shape, dtype): (&[u8], &[usize], Dtype)) -> Result<Self> {
        init();
        let count: usize = shape.iter().product();
        if count * dtype.size() != bytes.len() {
            return Err(MlxError::Shape(format!(
                "{} bytes are not {shape:?} of {dtype:?}",
                bytes.len()
            )));
        }

        let dims = shape
            .iter()
            .map(|dim| c_int::try_from(*dim))
            .collect::<std::result::Result<Vec<c_int>, _>>()
            .map_err(|_| MlxError::Shape(format!("{shape:?} has a dimension too large")))?;
        let rank = c_int::try_from(dims.len())
            .map_err(|_| MlxError::Shape("too many dimensions".to_owned()))?;
        // SAFETY: the data and shape are valid for the call, which copies them.
        let handle = unsafe {
            ffi::mlx_array_new_data(bytes.as_ptr().cast(), dims.as_ptr(), rank, dtype.code())
        };
        Ok(Self(handle))
    }

    /// A new `float32` array holding a copy of `values` in the given shape.
    ///
    /// # Errors
    ///
    /// As [`Array::from_bytes`].
    pub fn from_f32((values, shape): (&[f32], &[usize])) -> Result<Self> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Self::from_bytes((&bytes, shape, Dtype::F32))
    }

    /// A new `uint32` array holding a copy of `values` in the given shape.
    ///
    /// # Errors
    ///
    /// As [`Array::from_bytes`].
    pub fn from_u32((values, shape): (&[u32], &[usize])) -> Result<Self> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Self::from_bytes((&bytes, shape, Dtype::U32))
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        // SAFETY: the handle is valid while `self` lives.
        let rank = unsafe { ffi::mlx_array_ndim(self.0) };
        if rank == 0 {
            return Vec::new();
        }

        // SAFETY: as above.
        let start = unsafe { ffi::mlx_array_shape(self.0) };
        // SAFETY: MLX returns `rank` dimensions valid while the array lives.
        let dims = unsafe { std::slice::from_raw_parts(start, rank) };
        dims.iter()
            .map(|dim| usize::try_from(*dim).unwrap_or(0))
            .collect()
    }

    /// The element type, or `None` for one this crate does not name.
    #[must_use]
    pub fn dtype(&self) -> Option<Dtype> {
        // SAFETY: the handle is valid while `self` lives.
        Dtype::from_code(unsafe { ffi::mlx_array_dtype(self.0) })
    }

    /// Runs the graph that computes this array.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn eval(&self) -> Result<()> {
        // SAFETY: the handle is valid while `self` lives.
        check(unsafe { ffi::mlx_array_eval(self.0) })
    }

    /// The array as `float32`, row-major, computed and copied out.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn to_f32(&self, stream: &Stream) -> Result<Vec<f32>> {
        let converted = self.astype((Dtype::F32, stream))?;
        // SAFETY: both handles are valid for the call.
        let dense =
            produce(|out| unsafe { ffi::mlx_contiguous(out, converted.0, false, stream.0) })?;
        dense.eval()?;
        // SAFETY: the handle is valid.
        let count = unsafe { ffi::mlx_array_size(dense.0) };
        // SAFETY: an evaluated, row-contiguous `float32` array holds `count` values at this address while it lives.
        let values = {
            // SAFETY: the handle is valid.
            let start = unsafe { ffi::mlx_array_data_float32(dense.0) };
            // SAFETY: an evaluated, row-contiguous array of this type holds `count` values there while it lives.
            unsafe { std::slice::from_raw_parts(start, count) }
        };
        Ok(values.to_vec())
    }

    /// The array as `int32` or `uint32` values widened to `i64`, computed and copied out.
    ///
    /// # Errors
    ///
    /// MLX's error, or [`MlxError::Shape`] for another element type.
    pub fn to_i64(&self, stream: &Stream) -> Result<Vec<i64>> {
        // SAFETY: both handles are valid for the call.
        let dense = produce(|out| unsafe { ffi::mlx_contiguous(out, self.0, false, stream.0) })?;
        dense.eval()?;
        // SAFETY: the handle is valid.
        let count = unsafe { ffi::mlx_array_size(dense.0) };
        match dense.dtype() {
            Some(Dtype::I32) => {
                // SAFETY: an evaluated contiguous `int32` array holds `count` values while it lives.
                let values = {
                    // SAFETY: the handle is valid.
                    let start = unsafe { ffi::mlx_array_data_int32(dense.0) };
                    // SAFETY: an evaluated, row-contiguous array of this type holds `count` values there while it lives.
                    unsafe { std::slice::from_raw_parts(start, count) }
                };
                Ok(values.iter().map(|value| i64::from(*value)).collect())
            }
            Some(Dtype::U32) => {
                // SAFETY: as above, for `uint32`.
                let values = {
                    // SAFETY: the handle is valid.
                    let start = unsafe { ffi::mlx_array_data_uint32(dense.0) };
                    // SAFETY: an evaluated, row-contiguous array of this type holds `count` values there while it lives.
                    unsafe { std::slice::from_raw_parts(start, count) }
                };
                Ok(values.iter().map(|value| i64::from(*value)).collect())
            }
            other => Err(MlxError::Shape(format!(
                "{other:?} is not an integer array"
            ))),
        }
    }

    /// The same values as another type.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn astype(&self, (dtype, stream): (Dtype, &Stream)) -> Result<Self> {
        // SAFETY: the handles are valid for the call.
        produce(|out| unsafe { ffi::mlx_astype(out, self.0, dtype.code(), stream.0) })
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: this value owns the handle and frees it once.
        unsafe { ffi::mlx_array_free(self.0) };
    }
}

/// Runs the graphs of several arrays at once.
///
/// # Errors
///
/// MLX's error.
pub fn eval(arrays: &[&Array]) -> Result<()> {
    init();
    // SAFETY: a new vector, freed below.
    let vector = unsafe { ffi::mlx_vector_array_new() };
    let mut status = 0;
    for array in arrays {
        // SAFETY: both handles are valid; the vector keeps its own reference.
        status |= unsafe { ffi::mlx_vector_array_append_value(vector, array.0) };
    }

    if status == 0 {
        // SAFETY: the vector is valid.
        status = unsafe { ffi::mlx_eval(vector) };
    }

    // SAFETY: the vector was made here and is freed once.
    unsafe { ffi::mlx_vector_array_free(vector) };
    check(status)
}

/// A matrix quantized by MLX: codes packed in `uint32`, a scale per group, and for the affine mode a bias per group.
pub struct Quantized<'a> {
    /// The codes, `[..., rows, cols * bits / 32]`.
    pub codes: &'a Array,
    /// The scales, `[..., rows, cols / group]`.
    pub scales: &'a Array,
    /// The biases of the affine mode.
    pub biases: Option<&'a Array>,
    /// Values per group.
    pub group: i32,
    /// Bits per value.
    pub bits: i32,
    /// MLX's mode: `affine`, `mxfp4`, `nvfp4`, `mxfp8`.
    pub mode: &'a str,
}

impl Quantized<'_> {
    /// The C pieces shared by the quantized operations.
    fn parts(
        &self,
    ) -> Result<(
        ffi::mlx_optional_int,
        ffi::mlx_optional_int,
        CString,
        ffi::mlx_array,
    )> {
        let mode =
            CString::new(self.mode).map_err(|_| MlxError::Shape("a mode with a NUL".to_owned()))?;
        let some = |value| ffi::mlx_optional_int {
            value,
            has_value: true,
        };
        Ok((
            some(self.group),
            some(self.bits),
            mode,
            self.biases.map_or(NONE, |biases| biases.0),
        ))
    }

    /// `x @ Wᵀ` with this matrix as `W` (`[rows, cols]`): `x` is `[..., cols]`, the result `[..., rows]`.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn matmul(&self, (x, stream): (&Array, &Stream)) -> Result<Array> {
        let (group, bits, mode, biases) = self.parts()?;
        // SAFETY: every handle is valid for the call, and the mode is NUL-terminated.
        produce(|out| unsafe {
            ffi::mlx_quantized_matmul(
                out,
                x.0,
                self.codes.0,
                self.scales.0,
                biases,
                true,
                group,
                bits,
                mode.as_ptr(),
                stream.0,
            )
        })
    }

    /// `x @ W[index]ᵀ` for a stack of matrices `[n, rows, cols]`, one chosen per row by `indices` (`gather_qmm`).
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn gather_matmul(&self, (x, indices, stream): (&Array, &Array, &Stream)) -> Result<Array> {
        let (group, bits, mode, biases) = self.parts()?;
        // SAFETY: every handle is valid for the call, and the mode is NUL-terminated.
        produce(|out| unsafe {
            ffi::mlx_gather_qmm(
                out,
                x.0,
                self.codes.0,
                self.scales.0,
                biases,
                NONE,
                indices.0,
                true,
                group,
                bits,
                mode.as_ptr(),
                NONE,
                false,
                stream.0,
            )
        })
    }

    /// The matrix's values as `float32`.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn dequantize(&self, stream: &Stream) -> Result<Array> {
        let (group, bits, mode, biases) = self.parts()?;
        let dtype = ffi::mlx_optional_dtype {
            value: Dtype::F32.code(),
            has_value: true,
        };
        // SAFETY: every handle is valid for the call, and the mode is NUL-terminated.
        produce(|out| unsafe {
            ffi::mlx_dequantize(
                out,
                self.codes.0,
                self.scales.0,
                biases,
                group,
                bits,
                mode.as_ptr(),
                NONE,
                dtype,
                stream.0,
            )
        })
    }
}

/// Defines element-wise operations of two arrays (broadcasting as `NumPy` does).
macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident => $call:ident;)*) => {
        impl Array {
            $(
                $(#[$doc])*
                ///
                /// # Errors
                ///
                /// MLX's error, such as shapes that do not broadcast.
                pub fn $name(&self, (other, stream): (&Array, &Stream)) -> Result<Array> {
                    // SAFETY: every handle is valid for the call.
                    produce(|out| unsafe { ffi::$call(out, self.0, other.0, stream.0) })
                }
            )*
        }
    };
}

binary! {
    /// `self + other`.
    add => mlx_add;
    /// `self - other`.
    subtract => mlx_subtract;
    /// `self * other`.
    multiply => mlx_multiply;
    /// `self / other`.
    divide => mlx_divide;
    /// The larger of the two.
    maximum => mlx_maximum;
    /// The matrix product over the last two axes, batched over the others.
    matmul => mlx_matmul;
    /// `log(e^self + e^other)`, computed without overflow.
    logaddexp => mlx_logaddexp;
}

/// Defines element-wise operations of one array.
macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident => $call:ident;)*) => {
        impl Array {
            $(
                $(#[$doc])*
                ///
                /// # Errors
                ///
                /// MLX's error.
                pub fn $name(&self, stream: &Stream) -> Result<Array> {
                    // SAFETY: both handles are valid for the call.
                    produce(|out| unsafe { ffi::$call(out, self.0, stream.0) })
                }
            )*
        }
    };
}

unary! {
    /// `1 / (1 + e^-x)`.
    sigmoid => mlx_sigmoid;
    /// `e^x`.
    exp => mlx_exp;
    /// The square root.
    sqrt => mlx_sqrt;
    /// `1 / sqrt(x)`.
    rsqrt => mlx_rsqrt;
    /// `|x|`.
    abs => mlx_abs;
    /// -1, 0 or 1.
    sign => mlx_sign;
    /// `-x`.
    negative => mlx_negative;
    /// `x²`.
    square => mlx_square;
}

/// Dimensions as mlx-c takes them.
fn dims(values: &[i64]) -> Result<Vec<c_int>> {
    values
        .iter()
        .map(|value| c_int::try_from(*value))
        .collect::<std::result::Result<Vec<c_int>, _>>()
        .map_err(|_| MlxError::Shape(format!("{values:?} does not fit 32 bits")))
}

impl Array {
    /// A `float32` scalar.
    ///
    /// # Errors
    ///
    /// As [`Array::from_bytes`].
    pub fn scalar(value: f32) -> Result<Self> {
        Self::from_f32((&[value], &[]))
    }

    /// The same values in another shape; one dimension may be -1.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn reshape(&self, (shape, stream): (&[i64], &Stream)) -> Result<Self> {
        let shape = dims(shape)?;
        // SAFETY: the handles are valid and the shape holds `len` dimensions.
        produce(|out| unsafe {
            ffi::mlx_reshape(out, self.0, shape.as_ptr(), shape.len(), stream.0)
        })
    }

    /// The axes in another order.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn transpose(&self, (axes, stream): (&[i64], &Stream)) -> Result<Self> {
        let axes = dims(axes)?;
        // SAFETY: the handles are valid and the axes hold `len` values.
        produce(|out| unsafe {
            ffi::mlx_transpose_axes(out, self.0, axes.as_ptr(), axes.len(), stream.0)
        })
    }

    /// The part `start..stop` of every axis.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn slice(&self, (start, stop, stream): (&[i64], &[i64], &Stream)) -> Result<Self> {
        let (start, stop) = (dims(start)?, dims(stop)?);
        let strides = vec![1; start.len()];
        // SAFETY: the handles are valid and the three lists hold `len` values each.
        produce(|out| unsafe {
            ffi::mlx_slice(
                out,
                self.0,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                stream.0,
            )
        })
    }

    /// The part `start..stop` of one axis.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn take_range(
        &self,
        ((axis, start, stop), stream): ((usize, i64, i64), &Stream),
    ) -> Result<Self> {
        let shape = self.shape();
        let mut first = vec![0i64; shape.len()];
        let mut last: Vec<i64> = shape
            .iter()
            .map(|dim| i64::try_from(*dim).unwrap_or(i64::MAX))
            .collect();
        if axis >= shape.len() {
            return Err(MlxError::Shape(format!("no axis {axis} in {shape:?}")));
        }

        first[axis] = start;
        last[axis] = stop;
        self.slice((&first, &last, stream))
    }

    /// The sum over one axis.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn sum(&self, ((axis, keep), stream): ((i32, bool), &Stream)) -> Result<Self> {
        // SAFETY: the handles are valid for the call.
        produce(|out| unsafe { ffi::mlx_sum_axis(out, self.0, axis, keep, stream.0) })
    }

    /// The mean over one axis.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn mean(&self, ((axis, keep), stream): ((i32, bool), &Stream)) -> Result<Self> {
        // SAFETY: the handles are valid for the call.
        produce(|out| unsafe { ffi::mlx_mean_axis(out, self.0, axis, keep, stream.0) })
    }

    /// The softmax over one axis, computed in `float32` (`precise`).
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn softmax(&self, (axis, stream): (i32, &Stream)) -> Result<Self> {
        // SAFETY: the handles are valid for the call.
        produce(|out| unsafe { ffi::mlx_softmax_axis(out, self.0, axis, true, stream.0) })
    }
}

/// Joins arrays along an axis.
///
/// # Errors
///
/// MLX's error.
pub fn concatenate((arrays, axis, stream): (&[&Array], i32, &Stream)) -> Result<Array> {
    init();
    // SAFETY: a new vector, freed below.
    let vector = unsafe { ffi::mlx_vector_array_new() };
    let mut status = 0;
    for array in arrays {
        // SAFETY: both handles are valid; the vector keeps its own reference.
        status |= unsafe { ffi::mlx_vector_array_append_value(vector, array.0) };
    }

    let result = match status {
        // SAFETY: the vector and stream are valid for the call.
        0 => produce(|out| unsafe { ffi::mlx_concatenate_axis(out, vector, axis, stream.0) }),
        _ => check(status).map(|()| Array(NONE)),
    };
    // SAFETY: the vector was made here and is freed once.
    unsafe { ffi::mlx_vector_array_free(vector) };
    result
}
