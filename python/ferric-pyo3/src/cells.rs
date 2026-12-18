// Copyright 2022 The Ferric AI Project Developers
//! Samples into columns.
//!
//! Each query field becomes one column per scalar it holds: `x` for a scalar,
//! `x[i]` for the cells of an indexed variable or a vector, `x[i,j]` for two
//! indices, and so on. A sample that lacks a cell, because an array is
//! shorter in it or a value is undefined, leaves that column missing in its
//! row.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

/// One scalar of a sample.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
}

/// Values that can be split into [`Cell`]s, each at a path of indices.
pub trait ToCells {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>);
}

macro_rules! to_cells_as {
    ($variant:ident, $target:ty, $($ty:ty),*) => {
        $(impl ToCells for $ty {
            fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
                out.cell(path, Cell::$variant(*self as $target));
            }
        })*
    };
}

to_cells_as!(I64, i64, i8, i16, i32, i64, isize);
to_cells_as!(U64, u64, u8, u16, u32, u64, usize);
to_cells_as!(F64, f64, f32, f64);

impl ToCells for bool {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        out.cell(path, Cell::Bool(*self));
    }
}

impl ToCells for String {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        out.cell(path, Cell::Str(self.clone()));
    }
}

impl<T: ToCells> ToCells for Option<T> {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        if let Some(value) = self {
            value.to_cells(path, out);
        }
    }
}

fn indexed<'a, T: ToCells + 'a>(
    items: impl Iterator<Item = &'a T>,
    path: &mut Vec<usize>,
    out: &mut FieldWriter<'_>,
) {
    for (i, item) in items.enumerate() {
        path.push(i);
        item.to_cells(path, out);
        path.pop();
    }
}

impl<T: ToCells> ToCells for Vec<T> {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        indexed(self.iter(), path, out);
    }
}

impl<T: ToCells, const N: usize> ToCells for [T; N] {
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        indexed(self.iter(), path, out);
    }
}

impl<T, R, C, S> ToCells for nalgebra::Matrix<T, R, C, S>
where
    T: ToCells + nalgebra::Scalar,
    R: nalgebra::Dim,
    C: nalgebra::Dim,
    S: nalgebra::RawStorage<T, R, C>,
{
    fn to_cells(&self, path: &mut Vec<usize>, out: &mut FieldWriter<'_>) {
        // A vector has one index per cell; a matrix has a row and a column.
        let vector = C::try_to_usize() == Some(1);
        for r in 0..self.nrows() {
            path.push(r);
            for c in 0..self.ncols() {
                if !vector {
                    path.push(c);
                }
                self[(r, c)].to_cells(path, out);
                if !vector {
                    path.pop();
                }
            }
            path.pop();
        }
    }
}

/// The values of one column, all of one kind.
enum Data {
    Bool(Vec<u8>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F64(Vec<f64>),
    Str(Vec<Option<String>>),
}

impl Data {
    fn for_cell(cell: &Cell) -> Data {
        match cell {
            Cell::Bool(_) => Data::Bool(Vec::new()),
            Cell::I64(_) => Data::I64(Vec::new()),
            Cell::U64(_) => Data::U64(Vec::new()),
            Cell::F64(_) => Data::F64(Vec::new()),
            Cell::Str(_) => Data::Str(Vec::new()),
        }
    }

    fn len(&self) -> usize {
        match self {
            Data::Bool(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::U64(v) => v.len(),
            Data::F64(v) => v.len(),
            Data::Str(v) => v.len(),
        }
    }

    fn push(&mut self, cell: Cell) {
        match (self, cell) {
            (Data::Bool(v), Cell::Bool(x)) => v.push(x as u8),
            (Data::I64(v), Cell::I64(x)) => v.push(x),
            (Data::U64(v), Cell::U64(x)) => v.push(x),
            (Data::F64(v), Cell::F64(x)) => v.push(x),
            (Data::Str(v), Cell::Str(x)) => v.push(Some(x)),
            // A path always holds the same Rust type, so the same kind.
            _ => unreachable!("a column's cells changed kind"),
        }
    }

    fn push_missing(&mut self) {
        match self {
            Data::Bool(v) => v.push(0),
            Data::I64(v) => v.push(0),
            Data::U64(v) => v.push(0),
            Data::F64(v) => v.push(f64::NAN),
            Data::Str(v) => v.push(None),
        }
    }
}

struct Column {
    path: Vec<usize>,
    data: Data,
    /// One per row: `true` where the row has no value.
    missing: Vec<bool>,
    any_missing: bool,
}

impl Column {
    fn new(path: Vec<usize>, cell: &Cell, rows_before: usize) -> Column {
        let mut column = Column {
            path,
            data: Data::for_cell(cell),
            missing: Vec::new(),
            any_missing: false,
        };
        for _ in 0..rows_before {
            column.push_missing();
        }
        column
    }

    fn push_missing(&mut self) {
        self.data.push_missing();
        self.missing.push(true);
        self.any_missing = true;
    }
}

/// The columns of one query field.
struct FieldColumns {
    name: &'static str,
    columns: Vec<Column>,
    by_path: HashMap<Vec<usize>, usize>,
    /// The column after the last one written: cells usually come in the same
    /// order in every row, so this is where the next one usually goes.
    cursor: usize,
}

/// Writes the cells of one field of one row.
pub struct FieldWriter<'a> {
    field: &'a mut FieldColumns,
    row: usize,
}

impl FieldWriter<'_> {
    /// Records `cell` at `path` in the current row.
    pub fn cell(&mut self, path: &[usize], cell: Cell) {
        let field = &mut *self.field;
        let index = if field
            .columns
            .get(field.cursor)
            .is_some_and(|column| column.path == path)
        {
            field.cursor
        } else if let Some(&index) = field.by_path.get(path) {
            index
        } else {
            let index = field.columns.len();
            field
                .columns
                .push(Column::new(path.to_vec(), &cell, self.row));
            field.by_path.insert(path.to_vec(), index);
            index
        };
        let column = &mut field.columns[index];
        column.data.push(cell);
        column.missing.push(false);
        field.cursor = index + 1;
    }
}

/// The samples drawn so far, as columns.
pub struct Rows {
    fields: Vec<FieldColumns>,
    log_weights: Option<Vec<f64>>,
    rows: usize,
}

impl Rows {
    /// Columns for queries with these names, plus a `log_weight` column when
    /// `weighted`.
    pub fn new(names: &[&'static str], weighted: bool) -> Rows {
        Rows {
            fields: names
                .iter()
                .map(|&name| FieldColumns {
                    name,
                    columns: Vec::new(),
                    by_path: HashMap::new(),
                    cursor: 0,
                })
                .collect(),
            log_weights: weighted.then(Vec::new),
            rows: 0,
        }
    }

    /// Writes the value of query field number `index` in the current row.
    pub fn field<T: ToCells + ?Sized>(&mut self, index: usize, value: &T) {
        let field = &mut self.fields[index];
        field.cursor = 0;
        let mut writer = FieldWriter {
            field,
            row: self.rows,
        };
        value.to_cells(&mut Vec::new(), &mut writer);
    }

    /// Writes the log weight of the current row.
    pub fn log_weight(&mut self, log_weight: f64) {
        if let Some(log_weights) = &mut self.log_weights {
            log_weights.push(log_weight);
        }
    }

    /// Ends the current row: every column it did not write is missing in it.
    pub fn end_row(&mut self) {
        self.rows += 1;
        for field in &mut self.fields {
            for column in &mut field.columns {
                if column.data.len() < self.rows {
                    column.push_missing();
                }
            }
        }
    }

    /// The number of rows ended so far.
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether no row has ended yet.
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The columns as a Python dict:
    ///
    /// - `"num_samples"`: the number of rows;
    /// - `"columns"`: a list of `(field, path, kind, data, missing)` tuples,
    ///   in field order and, within a field, in path order. `kind` is one of
    ///   `"bool"`, `"i64"`, `"u64"`, `"f64"` and `"str"`. `data` is the
    ///   values as little-endian bytes (`u8` for bools), or a list of strings
    ///   and `None`s for `"str"`. `missing` is the bytes of a bool mask, or
    ///   `None` when no row is missing;
    /// - `"log_weight"`: the log weights as `f64` bytes, or `None`.
    pub fn into_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let columns = PyList::empty(py);
        for mut field in self.fields {
            field.columns.sort_by(|a, b| a.path.cmp(&b.path));
            for column in field.columns {
                let path = PyTuple::new(py, &column.path)?;
                let (kind, data): (&str, Bound<'_, PyAny>) = match &column.data {
                    Data::Bool(v) => ("bool", PyBytes::new(py, v).into_any()),
                    Data::I64(v) => ("i64", bytes_of(py, v, |x| x.to_le_bytes())),
                    Data::U64(v) => ("u64", bytes_of(py, v, |x| x.to_le_bytes())),
                    Data::F64(v) => ("f64", bytes_of(py, v, |x| x.to_le_bytes())),
                    Data::Str(v) => ("str", PyList::new(py, v)?.into_any()),
                };
                let missing = if column.any_missing {
                    let mask: Vec<u8> = column.missing.iter().map(|&m| m as u8).collect();
                    PyBytes::new(py, &mask).into_any()
                } else {
                    py.None().into_bound(py)
                };
                columns.append((field.name, path, kind, data, missing))?;
            }
        }
        let result = PyDict::new(py);
        result.set_item("num_samples", self.rows)?;
        result.set_item("columns", columns)?;
        match &self.log_weights {
            Some(v) => result.set_item("log_weight", bytes_of(py, v, |x| x.to_le_bytes()))?,
            None => result.set_item("log_weight", py.None())?,
        }
        Ok(result.into_any())
    }
}

fn bytes_of<'py, T: Copy, const N: usize>(
    py: Python<'py>,
    values: &[T],
    to_bytes: impl Fn(T) -> [u8; N],
) -> Bound<'py, PyAny> {
    let mut bytes = Vec::with_capacity(values.len() * N);
    for &value in values {
        bytes.extend_from_slice(&to_bytes(value));
    }
    PyBytes::new(py, &bytes).into_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths(rows: &Rows, field: usize) -> Vec<Vec<usize>> {
        rows.fields[field]
            .columns
            .iter()
            .map(|c| c.path.clone())
            .collect()
    }

    #[test]
    fn scalars_vectors_and_matrices_become_columns() {
        let mut rows = Rows::new(&["a", "b", "m"], true);
        let v = nalgebra::DVector::from_vec(vec![1.0, 2.0]);
        let m = nalgebra::DMatrix::from_row_slice(2, 2, &[1, 2, 3, 4]);
        rows.field(0, &true);
        rows.field(1, &v);
        rows.field(2, &m);
        rows.log_weight(-1.0);
        rows.end_row();
        assert_eq!(rows.len(), 1);
        assert_eq!(paths(&rows, 0), vec![Vec::<usize>::new()]);
        assert_eq!(paths(&rows, 1), vec![vec![0], vec![1]]);
        assert_eq!(
            paths(&rows, 2),
            vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]
        );
        match &rows.fields[2].columns[1].data {
            Data::I64(v) => assert_eq!(v, &vec![2]),
            _ => panic!("matrix of i32 becomes i64 columns"),
        }
    }

    #[test]
    fn missing_cells_are_marked_and_new_columns_backfilled() {
        let mut rows = Rows::new(&["x"], false);
        rows.field(0, &vec![Some(1u64), None]);
        rows.end_row();
        rows.field(0, &vec![Some(2u64), Some(3), Some(4)]);
        rows.end_row();
        let field = &rows.fields[0];
        assert_eq!(paths(&rows, 0), vec![vec![0], vec![1], vec![2]]);
        let missing: Vec<_> = field.columns.iter().map(|c| c.missing.clone()).collect();
        assert_eq!(
            missing,
            vec![vec![false, false], vec![true, false], vec![true, false]]
        );
        assert!(!field.columns[0].any_missing);
        assert!(field.columns[1].any_missing);
    }

    #[test]
    fn strings_and_arrays_and_optional_arrays() {
        let mut rows = Rows::new(&["s", "a", "o"], false);
        rows.field(0, &"hi".to_string());
        rows.field(1, &[1u8, 2]);
        rows.field(2, &None::<Vec<f32>>);
        rows.end_row();
        rows.field(0, &"yo".to_string());
        rows.field(1, &[3u8, 4]);
        rows.field(2, &Some(vec![0.5f32]));
        rows.end_row();
        match &rows.fields[0].columns[0].data {
            Data::Str(v) => assert_eq!(v, &vec![Some("hi".into()), Some("yo".into())]),
            _ => panic!("strings are str columns"),
        }
        match &rows.fields[2].columns[0].data {
            Data::F64(v) => {
                assert!(v[0].is_nan());
                assert_eq!(v[1], 0.5);
            }
            _ => panic!("f32 becomes f64"),
        }
        assert_eq!(rows.fields[2].columns[0].missing, vec![true, false]);
        let mut empty = Rows::new(&[], false);
        assert!(empty.is_empty());
        empty.end_row();
        assert!(!empty.is_empty());
    }
}
