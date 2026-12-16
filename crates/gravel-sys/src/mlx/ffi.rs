//! The functions of mlx-c v0.8.0 that [`super`] uses, declared by hand from its headers (`mlx/c/*.h`). Every handle is
//! a struct holding one pointer, passed by value.

#![allow(
    non_camel_case_types,
    reason = "the C names, so that they can be found in mlx-c's headers"
)]

use std::ffi::{c_char, c_int, c_void};

/// `mlx_array`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct mlx_array {
    /// The C++ object.
    pub(super) ctx: *mut c_void,
}

/// `mlx_stream`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct mlx_stream {
    /// The C++ object.
    pub(super) ctx: *mut c_void,
}

/// `mlx_vector_array`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct mlx_vector_array {
    /// The C++ object.
    pub(super) ctx: *mut c_void,
}

/// `mlx_optional_int`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct mlx_optional_int {
    /// The value, if `has_value`.
    pub(super) value: c_int,
    /// Whether there is one.
    pub(super) has_value: bool,
}

/// `mlx_optional_dtype`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct mlx_optional_dtype {
    /// The value, if `has_value`.
    pub(super) value: c_int,
    /// Whether there is one.
    pub(super) has_value: bool,
}

/// `mlx_error_handler_func`.
pub(super) type mlx_error_handler_func = unsafe extern "C" fn(*const c_char, *mut c_void);

#[allow(
    clippy::too_many_arguments,
    reason = "foreign functions, whose signatures are mlx-c's (AGENTS.md)"
)]
unsafe extern "C" {
    pub(super) fn mlx_set_error_handler(
        handler: mlx_error_handler_func,
        data: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
    );

    pub(super) fn mlx_default_gpu_stream_new() -> mlx_stream;
    pub(super) fn mlx_default_cpu_stream_new() -> mlx_stream;
    pub(super) fn mlx_stream_free(stream: mlx_stream) -> c_int;
    pub(super) fn mlx_synchronize(stream: mlx_stream) -> c_int;

    pub(super) fn mlx_array_new() -> mlx_array;
    pub(super) fn mlx_array_free(array: mlx_array) -> c_int;
    pub(super) fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: c_int,
    ) -> mlx_array;
    pub(super) fn mlx_array_ndim(array: mlx_array) -> usize;
    pub(super) fn mlx_array_shape(array: mlx_array) -> *const c_int;
    pub(super) fn mlx_array_size(array: mlx_array) -> usize;
    pub(super) fn mlx_array_dtype(array: mlx_array) -> c_int;
    pub(super) fn mlx_array_eval(array: mlx_array) -> c_int;
    pub(super) fn mlx_array_data_float32(array: mlx_array) -> *const f32;
    pub(super) fn mlx_array_data_uint32(array: mlx_array) -> *const u32;
    pub(super) fn mlx_array_data_int32(array: mlx_array) -> *const i32;

    pub(super) fn mlx_vector_array_new() -> mlx_vector_array;
    pub(super) fn mlx_vector_array_free(vector: mlx_vector_array) -> c_int;
    pub(super) fn mlx_vector_array_append_value(
        vector: mlx_vector_array,
        value: mlx_array,
    ) -> c_int;
    pub(super) fn mlx_eval(outputs: mlx_vector_array) -> c_int;

    pub(super) fn mlx_astype(
        result: *mut mlx_array,
        array: mlx_array,
        dtype: c_int,
        stream: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_contiguous(
        result: *mut mlx_array,
        array: mlx_array,
        allow_col_major: bool,
        stream: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_quantized_matmul(
        result: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        stream: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_gather_qmm(
        result: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        lhs_indices: mlx_array,
        rhs_indices: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        sorted_indices: bool,
        stream: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_dequantize(
        result: *mut mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        dtype: mlx_optional_dtype,
        stream: mlx_stream,
    ) -> c_int;

    pub(super) fn mlx_add(r: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_subtract(
        r: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_multiply(
        r: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_divide(r: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream)
    -> c_int;
    pub(super) fn mlx_maximum(
        r: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_matmul(r: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream)
    -> c_int;
    pub(super) fn mlx_logaddexp(
        r: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_sigmoid(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_exp(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_sqrt(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_rsqrt(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_abs(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_sign(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_negative(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_square(r: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub(super) fn mlx_reshape(
        r: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_transpose_axes(
        r: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_slice(
        r: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_concatenate_axis(
        r: *mut mlx_array,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_sum_axis(
        r: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keep: bool,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_mean_axis(
        r: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keep: bool,
        s: mlx_stream,
    ) -> c_int;
    pub(super) fn mlx_softmax_axis(
        r: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        precise: bool,
        s: mlx_stream,
    ) -> c_int;
}
