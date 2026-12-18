// Copyright 2022 The Ferric AI Project Developers
//! Python values into model fields.
//!
//! The Python side has already turned numpy arrays, masked arrays and pandas
//! values into plain Python values: `bool`, `int`, `float`, `str`, `None` and
//! nested lists. This module checks and converts those.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

/// Types the bindings can build from a Python value.
pub trait FromPy: Sized {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self>;
}

/// Converts the value given for the model field `name`, naming the field in
/// any error.
pub fn field<T: FromPy>(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<T> {
    T::from_py(obj).map_err(|err| {
        let py = obj.py();
        let message = format!("`{name}`: {}", err.value(py));
        if err.is_instance_of::<PyTypeError>(py) {
            PyTypeError::new_err(message)
        } else {
            PyValueError::new_err(message)
        }
    })
}

macro_rules! from_py_by_extract {
    ($($ty:ty),*) => {
        $(impl FromPy for $ty {
            fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                obj.extract::<$ty>().map_err(Into::into)
            }
        })*
    };
}

from_py_by_extract!(
    bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, String
);

impl<T: FromPy> FromPy for Option<T> {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            Ok(None)
        } else {
            T::from_py(obj).map(Some)
        }
    }
}

/// The items of a list or tuple.
fn items<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Ok(list) = obj.cast::<PyList>() {
        Ok(list.iter().collect())
    } else if let Ok(tuple) = obj.cast::<PyTuple>() {
        Ok(tuple.iter().collect())
    } else if obj.is_instance_of::<PyString>() {
        Err(PyTypeError::new_err("expected a list, got a string"))
    } else {
        Err(PyTypeError::new_err(format!(
            "expected a list, got {}",
            obj.get_type().name()?
        )))
    }
}

impl<T: FromPy> FromPy for Vec<T> {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        items(obj)?
            .iter()
            .enumerate()
            .map(|(i, item)| {
                T::from_py(item).map_err(|err| {
                    let py = obj.py();
                    let message = format!("item {i}: {}", err.value(py));
                    if err.is_instance_of::<PyTypeError>(py) {
                        PyTypeError::new_err(message)
                    } else {
                        PyValueError::new_err(message)
                    }
                })
            })
            .collect()
    }
}

impl<T: FromPy, const N: usize> FromPy for [T; N] {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values = Vec::<T>::from_py(obj)?;
        let len = values.len();
        values
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("expected {N} items, got {len}")))
    }
}

impl<T, R, C> FromPy for nalgebra::OMatrix<T, R, C>
where
    T: FromPy + nalgebra::Scalar,
    R: nalgebra::Dim,
    C: nalgebra::Dim,
    nalgebra::DefaultAllocator: nalgebra::allocator::Allocator<R, C>,
{
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = items(obj)?;
        // A vector (one column) is given as a flat list; anything else as a
        // list of rows.
        let (nrows, ncols, row_major) = if C::try_to_usize() == Some(1) {
            let values = rows
                .iter()
                .map(T::from_py)
                .collect::<PyResult<Vec<T>>>()?;
            (values.len(), 1, values)
        } else {
            let mut values = Vec::new();
            let mut ncols = None;
            for row in &rows {
                let row = Vec::<T>::from_py(row)?;
                match ncols {
                    None => ncols = Some(row.len()),
                    Some(n) if n != row.len() => {
                        return Err(PyValueError::new_err(format!(
                            "rows have different lengths, {n} and {}",
                            row.len()
                        )));
                    }
                    Some(_) => {}
                }
                values.extend(row);
            }
            (rows.len(), ncols.unwrap_or(0), values)
        };
        check_dim::<R>("rows", nrows)?;
        check_dim::<C>("columns", ncols)?;
        Ok(nalgebra::OMatrix::<T, R, C>::from_row_iterator_generic(
            R::from_usize(nrows),
            C::from_usize(ncols),
            row_major,
        ))
    }
}

fn check_dim<D: nalgebra::Dim>(what: &str, len: usize) -> PyResult<()> {
    match D::try_to_usize() {
        Some(fixed) if fixed != len => Err(PyValueError::new_err(format!(
            "expected {fixed} {what}, got {len}"
        ))),
        _ => Ok(()),
    }
}
