//! Text datasets of an HDF5 file, read whole.
//!
//! HDF5 stores text in two ways: each value at its own length, as anndata
//! writes it, or every value padded to one fixed length, as Cell Ranger writes
//! its gene names and barcodes. The fixed length is that of the longest value,
//! so it differs from file to file and any number can occur.

use hdf5_metno::types::{
    FixedAscii, FixedUnicode, TypeDescriptor as T, VarLenAscii, VarLenUnicode,
};
use hdf5_metno::{Dataset, H5Type};

use crate::{IoError, Result};

/// Longest fixed length read.
const LONGEST: usize = 65_536;

/// Memory for fixed-length values while they are converted: the names of
/// millions of cells are read in parts of this size.
const PART_BYTES: usize = 16 << 20;

/// Every value of a one-dimensional text dataset, of whichever kind and length.
///
/// # Errors
/// Returns [`IoError`] when the dataset is not text, when a fixed length is
/// above 65,536 bytes, or when a value is not UTF-8.
pub(crate) fn read_strings(ds: &Dataset) -> Result<Vec<String>> {
    // HDF5 converts between fixed lengths itself, padding a shorter value, so a
    // few buffer lengths serve every stored one. A shorter buffer would cut the
    // text without an error: each length goes to a buffer at least as long.
    macro_rules! fixed {
        ($text:ident, $stored:expr) => {
            match $stored {
                0..=32 => in_parts::<$text<32>>(ds),
                33..=128 => in_parts::<$text<128>>(ds),
                129..=1024 => in_parts::<$text<1024>>(ds),
                1025..=LONGEST => in_parts::<$text<LONGEST>>(ds),
                n => Err(IoError::InvalidLayout(format!(
                    "{}: text of {n} bytes per value is longer than the {LONGEST} bytes read",
                    ds.name()
                ))),
            }
        };
    }
    match ds
        .dtype()
        .and_then(|t| t.to_descriptor())
        .map_err(IoError::Hdf5)?
    {
        T::VarLenUnicode => to_strings(ds, ds.read_raw::<VarLenUnicode>()?.iter(), 0),
        T::VarLenAscii => to_strings(ds, ds.read_raw::<VarLenAscii>()?.iter(), 0),
        T::FixedAscii(n) => fixed!(FixedAscii, n),
        T::FixedUnicode(n) => fixed!(FixedUnicode, n),
        other => Err(IoError::InvalidLayout(format!(
            "{}: values of type {other} are not text",
            ds.name()
        ))),
    }
}

/// A fixed-length text dataset through buffers of type `S`.
fn in_parts<S: H5Type + AsRef<[u8]>>(ds: &Dataset) -> Result<Vec<String>> {
    let n = ds.size();
    let step = (PART_BYTES / std::mem::size_of::<S>()).max(1);
    let mut out = Vec::with_capacity(n);
    for a in (0..n).step_by(step) {
        let part = ds.read_slice_1d::<S, _>(a..(a + step).min(n))?;
        out.extend(to_strings(ds, part.iter(), a)?);
    }
    Ok(out)
}

/// The values as strings, the first of them the dataset's value `first`. The
/// type a file declares does not promise what its bytes are, so they are checked.
fn to_strings<'a, S: AsRef<[u8]> + 'a>(
    ds: &Dataset,
    values: impl Iterator<Item = &'a S>,
    first: usize,
) -> Result<Vec<String>> {
    values
        .enumerate()
        .map(|(i, v)| match std::str::from_utf8(v.as_ref()) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Err(IoError::InvalidLayout(format!(
                "{}: value {} is not UTF-8 text",
                ds.name(),
                first + i
            ))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_metno::File;

    fn file(name: &str) -> (File, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("polariseq_text_{name}_{}.h5", std::process::id()));
        (File::create(&path).unwrap(), path)
    }

    /// Values that fill `N` bytes, fall short of it, and are empty.
    fn write_fixed<const N: usize>(f: &File) -> (Dataset, Vec<String>) {
        let want = vec![
            "x".repeat(N),
            "y".repeat(N / 2),
            String::new(),
            "z".to_string(),
        ];
        let rows: Vec<FixedAscii<N>> = want
            .iter()
            .map(|s| FixedAscii::from_ascii(s.as_bytes()).unwrap())
            .collect();
        let ds = f
            .new_dataset_builder()
            .with_data(&rows)
            .create(format!("s{N}").as_str())
            .unwrap();
        (ds, want)
    }

    #[test]
    fn fixed_lengths_on_both_sides_of_every_buffer() {
        let (f, path) = file("fixed");
        macro_rules! check {
            ($($n:literal)*) => {$(
                let (ds, want) = write_fixed::<$n>(&f);
                assert_eq!(read_strings(&ds).unwrap(), want, "length {}", $n);
            )*};
        }
        check!(1 2 5 15 17 18 23 31 32 33 127 128 129 1023 1024 1025 5000 65536);
        let (ds, _) = write_fixed::<65537>(&f);
        let err = read_strings(&ds).unwrap_err().to_string();
        assert!(err.contains("65537 bytes"), "{err}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn values_read_in_several_parts_keep_their_order() {
        let (f, path) = file("parts");
        // 32 bytes a value in memory: one more value than two parts hold.
        let n = 2 * PART_BYTES / 32 + 1;
        let rows: Vec<FixedAscii<9>> = (0..n)
            .map(|i| FixedAscii::from_ascii(format!("{i}").as_bytes()).unwrap())
            .collect();
        let ds = f
            .new_dataset_builder()
            .with_data(&rows)
            .create("names")
            .unwrap();
        let got = read_strings(&ds).unwrap();
        assert_eq!(got.len(), n);
        assert!(got.iter().enumerate().all(|(i, s)| *s == i.to_string()));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn utf8_is_read_and_anything_else_is_an_error() {
        let (f, path) = file("utf8");
        let wide: Vec<FixedUnicode<7>> = vec!["α-β".parse().unwrap(), "é".parse().unwrap()];
        let ds = f
            .new_dataset_builder()
            .with_data(&wide)
            .create("fixed")
            .unwrap();
        assert_eq!(read_strings(&ds).unwrap(), ["α-β", "é"]);

        let own: Vec<VarLenUnicode> = vec!["α-β".parse().unwrap(), "".parse().unwrap()];
        let ds = f
            .new_dataset_builder()
            .with_data(&own)
            .create("own")
            .unwrap();
        assert_eq!(read_strings(&ds).unwrap(), ["α-β", ""]);

        let ds = f
            .new_dataset_builder()
            .with_data(&[1_i32, 2])
            .create("numbers")
            .unwrap();
        let err = read_strings(&ds).unwrap_err().to_string();
        assert!(err.contains("not text"), "{err}");
        let _ = std::fs::remove_file(path);
    }
}
