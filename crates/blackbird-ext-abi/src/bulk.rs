//! Contiguous arrays across the ABI boundary.
//!
//! A mod that maps a 200,000-cell field does not want to pay for JSON on
//! every call. These are `#[repr(C)]` borrowed views ([`BbSliceF64`],
//! [`BbSliceMutF64`], [`BbSliceU32`], [`BbBytes`]) and one owned transfer
//! ([`BbOwnedBytes`]).
//!
//! # The one invariant
//!
//! A slice is valid only while the call that handed it over is running.
//! The host owns the memory; the mod must not store the pointer, and the
//! conversion helpers here refuse a null pointer with a non-zero length
//! rather than manufacturing an empty slice — a null-with-length is a bug
//! in the caller, and answering it with `&[]` hides the bug until a
//! coefficient comes out as zero.

/// A borrowed `f64` array.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbSliceF64 {
    pub ptr: *const f64,
    pub len: usize,
}

/// A borrowed, mutable `f64` array.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbSliceMutF64 {
    pub ptr: *mut f64,
    pub len: usize,
}

/// A borrowed `u32` array (indices, masks, connectivity).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbSliceU32 {
    pub ptr: *const u32,
    pub len: usize,
}

/// A borrowed byte array (a packed mesh, a WGSL kernel, a JSON blob).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbBytes {
    pub ptr: *const u8,
    pub len: usize,
}

/// A heap allocation transferred to the other side of the boundary.
///
/// Whoever receives it owns it and must return it with the matching
/// release function ([`BbOwnedBytes::into_vec`] on the receiving side, or
/// the vtable's `free_bytes`), because the allocator that made it is not
/// necessarily the one that would free it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbOwnedBytes {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

/// Why a slice could not be viewed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BulkError {
    #[error("null pointer with length {len}: a slice must have a buffer, not just a length")]
    NullWithLength { len: usize },
    #[error("null pointer with capacity {cap}: an owned buffer cannot be empty-but-allocated")]
    NullWithCapacity { cap: usize },
    #[error("length {len} exceeds isize::MAX: the view is not addressable")]
    TooLong { len: usize },
    #[error(
        "pointer {ptr:#x} is not aligned for a {align}-byte array: a view of it would be \
         undefined behaviour, so pass the start of the buffer"
    )]
    Misaligned { ptr: usize, align: usize },
}

impl BbSliceF64 {
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }

    pub fn from_slice(v: &[f64]) -> Self {
        Self {
            ptr: v.as_ptr(),
            len: v.len(),
        }
    }

    /// Views the array.
    ///
    /// # Safety
    ///
    /// `ptr` must point to `len` initialized `f64` values that stay alive
    /// and unmutated for the returned lifetime.
    pub unsafe fn as_slice<'a>(&self) -> Result<&'a [f64], BulkError> {
        check::<f64>(self.ptr as usize, self.len)?;
        if self.len == 0 {
            // `slice::from_raw_parts` requires a non-null, aligned pointer
            // even for an empty slice; `empty()` carries a null one on
            // purpose, so the empty case is answered here, not by UB.
            return Ok(&[]);
        }
        Ok(std::slice::from_raw_parts(self.ptr, self.len))
    }
}

impl BbSliceMutF64 {
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }

    pub fn from_slice(v: &mut [f64]) -> Self {
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
        }
    }

    /// Views the array mutably.
    ///
    /// # Safety
    ///
    /// `ptr` must point to `len` initialized `f64` values that stay alive
    /// and are not aliased for the returned lifetime.
    pub unsafe fn as_mut_slice<'a>(&self) -> Result<&'a mut [f64], BulkError> {
        check::<f64>(self.ptr as usize, self.len)?;
        if self.len == 0 {
            // As `BbSliceF64::as_slice`: an empty view needs no buffer, and
            // handing a null pointer to `from_raw_parts_mut` is UB.
            return Ok(&mut []);
        }
        Ok(std::slice::from_raw_parts_mut(self.ptr, self.len))
    }
}

impl BbSliceU32 {
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }

    pub fn from_slice(v: &[u32]) -> Self {
        Self {
            ptr: v.as_ptr(),
            len: v.len(),
        }
    }

    /// Views the array.
    ///
    /// # Safety
    ///
    /// `ptr` must point to `len` initialized `u32` values that stay alive
    /// for the returned lifetime.
    pub unsafe fn as_slice<'a>(&self) -> Result<&'a [u32], BulkError> {
        check::<u32>(self.ptr as usize, self.len)?;
        if self.len == 0 {
            return Ok(&[]);
        }
        Ok(std::slice::from_raw_parts(self.ptr, self.len))
    }
}

impl BbBytes {
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }

    pub fn from_slice(v: &[u8]) -> Self {
        Self {
            ptr: v.as_ptr(),
            len: v.len(),
        }
    }

    /// Views the bytes.
    ///
    /// # Safety
    ///
    /// `ptr` must point to `len` initialized bytes that stay alive for the
    /// returned lifetime.
    pub unsafe fn as_slice<'a>(&self) -> Result<&'a [u8], BulkError> {
        check::<u8>(self.ptr as usize, self.len)?;
        if self.len == 0 {
            return Ok(&[]);
        }
        Ok(std::slice::from_raw_parts(self.ptr, self.len))
    }
}

impl BbOwnedBytes {
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    /// Moves a `Vec<u8>` across the boundary without copying.
    pub fn from_vec(v: Vec<u8>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        }
    }

    pub fn from_bytes(v: &[u8]) -> Self {
        Self::from_vec(v.to_vec())
    }

    /// Reclaims the buffer.
    ///
    /// # Safety
    ///
    /// This value must have come from [`BbOwnedBytes::from_vec`] in this
    /// same allocator, and must not be used again afterwards.
    pub unsafe fn into_vec(self) -> Result<Vec<u8>, BulkError> {
        if self.ptr.is_null() {
            if self.cap != 0 {
                return Err(BulkError::NullWithCapacity { cap: self.cap });
            }
            return Ok(Vec::new());
        }
        if self.len > self.cap {
            return Err(BulkError::TooLong { len: self.len });
        }
        Ok(Vec::from_raw_parts(self.ptr, self.len, self.cap))
    }

    /// Writes `bytes` into an out-parameter, replacing whatever was there.
    ///
    /// # Safety
    ///
    /// `out` must be a valid, writable, properly aligned pointer.
    pub unsafe fn put(out: *mut BbOwnedBytes, bytes: Vec<u8>) {
        out.write(Self::from_vec(bytes));
    }
}

/// Refuses a view that would be undefined behaviour to build.
///
/// A module is arbitrary code on the other side of an `extern "C"` boundary,
/// so every one of these is a value it can actually produce: a null buffer
/// with a length, a length past `isize::MAX`, or a pointer into the middle of
/// an array. The last one is the one that hurts — `from_raw_parts` requires
/// alignment for `T`, and an unaligned reference is UB that no `if` can
/// rescue afterwards.
fn check<T>(ptr: usize, len: usize) -> Result<(), BulkError> {
    if ptr == 0 {
        return if len == 0 {
            // `empty()` is a legal value: it means "no elements". The view
            // functions answer it with a static empty slice.
            Ok(())
        } else {
            Err(BulkError::NullWithLength { len })
        };
    }
    if len > isize::MAX as usize / std::mem::size_of::<T>().max(1) {
        return Err(BulkError::TooLong { len });
    }
    let align = std::mem::align_of::<T>();
    if !ptr.is_multiple_of(align) {
        return Err(BulkError::Misaligned { ptr, align });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_borrowed_slice_round_trips_and_a_null_with_length_is_refused() {
        let data = vec![1.0_f64, 2.0, 3.5];
        let s = BbSliceF64::from_slice(&data);
        assert_eq!(unsafe { s.as_slice().unwrap() }, &data[..]);
        let empty: &[f64] = &[];
        assert_eq!(unsafe { BbSliceF64::empty().as_slice().unwrap() }, empty);

        let broken = BbSliceF64 {
            ptr: std::ptr::null(),
            len: 4,
        };
        assert_eq!(
            unsafe { broken.as_slice() }.unwrap_err(),
            BulkError::NullWithLength { len: 4 }
        );
    }

    /// Gate: a module that passes a pointer into the middle of an array is
    /// refused, because an unaligned `&[f64]` is undefined behaviour and no
    /// check afterwards can rescue it. This used to build the reference and
    /// trust the module.
    #[test]
    fn a_misaligned_pointer_is_refused_by_address_and_alignment() {
        let data = [1.0_f64, 2.0, 3.0];
        let base = data.as_ptr() as usize;
        let misaligned = BbSliceF64 {
            ptr: (base + 1) as *const f64,
            len: 1,
        };
        assert_eq!(
            unsafe { misaligned.as_slice() }.unwrap_err(),
            BulkError::Misaligned {
                ptr: base + 1,
                align: 8
            }
        );
        // A `u8` view has no alignment requirement beyond 1, so the same
        // address is fine for bytes.
        let bytes = [0u8; 8];
        let as_bytes = BbBytes {
            ptr: (bytes.as_ptr() as usize + 1) as *const u8,
            len: 1,
        };
        assert_eq!(unsafe { as_bytes.as_slice() }.unwrap().len(), 1);
        // Bytes are the exception: `u32` and `f64` both refuse an odd address.
        let words = [1u32, 2, 3];
        let odd_words = BbSliceU32 {
            ptr: (words.as_ptr() as usize + 2) as *const u32,
            len: 1,
        };
        assert!(matches!(
            unsafe { odd_words.as_slice() },
            Err(BulkError::Misaligned { align: 4, .. })
        ));
        // An empty mutable view is legal and needs no buffer.
        assert!(unsafe { BbSliceMutF64::empty().as_mut_slice() }
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_length_past_isize_max_is_refused_rather_than_wrapped() {
        let huge = BbSliceF64 {
            ptr: std::ptr::NonNull::<f64>::dangling().as_ptr(),
            len: usize::MAX,
        };
        assert_eq!(
            unsafe { huge.as_slice() }.unwrap_err(),
            BulkError::TooLong { len: usize::MAX }
        );
    }

    #[test]
    fn an_owned_buffer_moves_without_copying_and_reclaims_its_capacity() {
        let payload: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let ptr = payload.as_ptr();
        let owned = BbOwnedBytes::from_vec(payload);
        assert_eq!(owned.len, 100_000);
        assert_eq!(owned.ptr, ptr as *mut u8, "from_vec must not copy");
        let back = unsafe { owned.into_vec().unwrap() };
        assert_eq!(back.len(), 100_000);
        assert_eq!(back[255], 255);
        assert_eq!(back[256], 0);
    }

    #[test]
    fn a_borrowed_u32_slice_and_bytes_view_agree_with_their_input() {
        let idx = vec![0u32, 2, 1];
        assert_eq!(unsafe { BbSliceU32::from_slice(&idx).as_slice().unwrap() }, &idx[..]);
        let bytes = b"@compute @workgroup_size(1) fn main() {}";
        assert_eq!(unsafe { BbBytes::from_slice(bytes).as_slice().unwrap() }, bytes);
        let mut field = vec![0.0_f64; 4];
        {
            let m = BbSliceMutF64::from_slice(&mut field);
            unsafe { m.as_mut_slice().unwrap() }.copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        }
        assert_eq!(field, vec![1.0, 2.0, 3.0, 4.0]);
    }
}
