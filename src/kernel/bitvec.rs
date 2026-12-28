//! Native `BitVec` / `UInt8`..`UInt64` operations (S3).
//!
//! Discipline, mirroring the verified `Nat.*` operations: a constant is
//! accelerated only after its definition has been checked symbolically
//! against Lean's defining equation on eigen variables
//! (`hc::bv::hc_verify_bv_op`): the `toNat` projection of the result must be
//! definitionally the native formula in the `toNat` projections of the
//! operands. Names are never trusted on their own; a hostile or merely
//! different definition simply fails verification and keeps the ordinary
//! delta-unfolding path (only-accept).
//!
//! A value-returning operation is reduced to `ofNat w r` with `r` the folded
//! literal. That is definitionally the original term because (a) the
//! verified equation fixes the result's `toNat` projection to `r`, (b) the
//! verified `ofNat` equation fixes `toNat (ofNat w r)` to `r % 2^w = r`, and
//! (c) `BitVec`/`UIntN`/`Fin` are eta structures whose only non-proof field
//! is that projection (checked at verification time), so a value is
//! determined up to definitional equality by its projection. Value ops are
//! therefore gated on the family's `ofNat` having verified too.
//!
//! `AITP_BV=0` disables verification and acceleration (A/B baseline),
//! `AITP_BV_SHADOW=1` additionally reduces every accelerated term through
//! the ordinary path and compares, falling back on mismatch, and
//! `AITP_BV_DEBUG=1` prints each candidate's verification outcome.

use super::Kernel;
use crate::arena::{expr::Node, name::Name};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const FAM_BITVEC: u8 = 0;
pub(super) const FAM_UINT8: u8 = 1;
pub(super) const FAM_UINT16: u8 = 2;
pub(super) const FAM_UINT32: u8 = 3;
pub(super) const FAM_UINT64: u8 = 4;

/// Operation codes; `0` in `FastConst::bv_op`'s low bits means none.
pub(super) mod op {
    pub const ADD: u8 = 1;
    pub const SUB: u8 = 2;
    pub const MUL: u8 = 3;
    pub const DIV: u8 = 4;
    pub const MOD: u8 = 5;
    pub const AND: u8 = 6;
    pub const OR: u8 = 7;
    pub const XOR: u8 = 8;
    pub const NOT: u8 = 9;
    pub const NEG: u8 = 10;
    pub const SHL: u8 = 11;
    pub const SHR: u8 = 12;
    pub const SSHR: u8 = 13;
    pub const ULT: u8 = 14;
    pub const ULE: u8 = 15;
    pub const SLT: u8 = 16;
    pub const SLE: u8 = 17;
    pub const OF_NAT: u8 = 18;
    pub const TO_NAT: u8 = 19;
}

/// Variant bits recorded per verified operation (`Kernel::bv_variants`).
pub(super) const V_SHIFT_NAT: u8 = 1 << 0;
pub(super) const V_SHIFT_MOD_W: u8 = 1 << 1;

#[inline]
pub(super) fn bv_code(family: u8, op: u8) -> u8 {
    (family << 5) | op
}

pub(super) fn family_width(family: u8) -> Option<u32> {
    match family {
        FAM_UINT8 => Some(8),
        FAM_UINT16 => Some(16),
        FAM_UINT32 => Some(32),
        FAM_UINT64 => Some(64),
        _ => None,
    }
}

pub(super) fn family_type_name(family: u8) -> &'static str {
    match family {
        FAM_BITVEC => "s6:BitVec",
        FAM_UINT8 => "s5:UInt8",
        FAM_UINT16 => "s6:UInt16",
        FAM_UINT32 => "s6:UInt32",
        _ => "s6:UInt64",
    }
}

pub(super) fn family_of_nat_name(family: u8) -> &'static str {
    match family {
        FAM_BITVEC => "s6:BitVecs5:ofNat",
        FAM_UINT8 => "s5:UInt8s5:ofNat",
        FAM_UINT16 => "s6:UInt16s5:ofNat",
        FAM_UINT32 => "s6:UInt32s5:ofNat",
        _ => "s6:UInt64s5:ofNat",
    }
}

fn family_mk_name(family: u8) -> &'static str {
    match family {
        FAM_BITVEC => "s6:BitVecs5:ofFin",
        FAM_UINT8 => "s5:UInt8s8:ofBitVec",
        FAM_UINT16 => "s6:UInt16s8:ofBitVec",
        FAM_UINT32 => "s6:UInt32s8:ofBitVec",
        _ => "s6:UInt64s8:ofBitVec",
    }
}

/// Candidate constants: encoded name, family, operation. A candidate is only
/// a prompt to attempt verification; nothing here is trusted.
pub(super) const SPECS: &[(&str, u8, u8)] = &[
    ("s6:BitVecs3:add", FAM_BITVEC, op::ADD),
    ("s6:BitVecs3:sub", FAM_BITVEC, op::SUB),
    ("s6:BitVecs3:mul", FAM_BITVEC, op::MUL),
    ("s6:BitVecs4:udiv", FAM_BITVEC, op::DIV),
    ("s6:BitVecs4:umod", FAM_BITVEC, op::MOD),
    ("s6:BitVecs3:and", FAM_BITVEC, op::AND),
    ("s6:BitVecs2:or", FAM_BITVEC, op::OR),
    ("s6:BitVecs3:xor", FAM_BITVEC, op::XOR),
    ("s6:BitVecs3:not", FAM_BITVEC, op::NOT),
    ("s6:BitVecs3:neg", FAM_BITVEC, op::NEG),
    ("s6:BitVecs9:shiftLeft", FAM_BITVEC, op::SHL),
    ("s6:BitVecs11:ushiftRight", FAM_BITVEC, op::SHR),
    ("s6:BitVecs11:sshiftRight", FAM_BITVEC, op::SSHR),
    ("s6:BitVecs3:ult", FAM_BITVEC, op::ULT),
    ("s6:BitVecs3:ule", FAM_BITVEC, op::ULE),
    ("s6:BitVecs3:slt", FAM_BITVEC, op::SLT),
    ("s6:BitVecs3:sle", FAM_BITVEC, op::SLE),
    ("s6:BitVecs5:ofNat", FAM_BITVEC, op::OF_NAT),
    ("s6:BitVecs5:toNat", FAM_BITVEC, op::TO_NAT),
    ("s5:UInt8s3:add", FAM_UINT8, op::ADD),
    ("s5:UInt8s3:sub", FAM_UINT8, op::SUB),
    ("s5:UInt8s3:mul", FAM_UINT8, op::MUL),
    ("s5:UInt8s3:div", FAM_UINT8, op::DIV),
    ("s5:UInt8s3:mod", FAM_UINT8, op::MOD),
    ("s5:UInt8s4:land", FAM_UINT8, op::AND),
    ("s5:UInt8s3:lor", FAM_UINT8, op::OR),
    ("s5:UInt8s3:xor", FAM_UINT8, op::XOR),
    ("s5:UInt8s10:complement", FAM_UINT8, op::NOT),
    ("s5:UInt8s3:neg", FAM_UINT8, op::NEG),
    ("s5:UInt8s9:shiftLeft", FAM_UINT8, op::SHL),
    ("s5:UInt8s10:shiftRight", FAM_UINT8, op::SHR),
    ("s5:UInt8s5:ofNat", FAM_UINT8, op::OF_NAT),
    ("s5:UInt8s5:toNat", FAM_UINT8, op::TO_NAT),
    ("s6:UInt16s3:add", FAM_UINT16, op::ADD),
    ("s6:UInt16s3:sub", FAM_UINT16, op::SUB),
    ("s6:UInt16s3:mul", FAM_UINT16, op::MUL),
    ("s6:UInt16s3:div", FAM_UINT16, op::DIV),
    ("s6:UInt16s3:mod", FAM_UINT16, op::MOD),
    ("s6:UInt16s4:land", FAM_UINT16, op::AND),
    ("s6:UInt16s3:lor", FAM_UINT16, op::OR),
    ("s6:UInt16s3:xor", FAM_UINT16, op::XOR),
    ("s6:UInt16s10:complement", FAM_UINT16, op::NOT),
    ("s6:UInt16s3:neg", FAM_UINT16, op::NEG),
    ("s6:UInt16s9:shiftLeft", FAM_UINT16, op::SHL),
    ("s6:UInt16s10:shiftRight", FAM_UINT16, op::SHR),
    ("s6:UInt16s5:ofNat", FAM_UINT16, op::OF_NAT),
    ("s6:UInt16s5:toNat", FAM_UINT16, op::TO_NAT),
    ("s6:UInt32s3:add", FAM_UINT32, op::ADD),
    ("s6:UInt32s3:sub", FAM_UINT32, op::SUB),
    ("s6:UInt32s3:mul", FAM_UINT32, op::MUL),
    ("s6:UInt32s3:div", FAM_UINT32, op::DIV),
    ("s6:UInt32s3:mod", FAM_UINT32, op::MOD),
    ("s6:UInt32s4:land", FAM_UINT32, op::AND),
    ("s6:UInt32s3:lor", FAM_UINT32, op::OR),
    ("s6:UInt32s3:xor", FAM_UINT32, op::XOR),
    ("s6:UInt32s10:complement", FAM_UINT32, op::NOT),
    ("s6:UInt32s3:neg", FAM_UINT32, op::NEG),
    ("s6:UInt32s9:shiftLeft", FAM_UINT32, op::SHL),
    ("s6:UInt32s10:shiftRight", FAM_UINT32, op::SHR),
    ("s6:UInt32s5:ofNat", FAM_UINT32, op::OF_NAT),
    ("s6:UInt32s5:toNat", FAM_UINT32, op::TO_NAT),
    ("s6:UInt64s3:add", FAM_UINT64, op::ADD),
    ("s6:UInt64s3:sub", FAM_UINT64, op::SUB),
    ("s6:UInt64s3:mul", FAM_UINT64, op::MUL),
    ("s6:UInt64s3:div", FAM_UINT64, op::DIV),
    ("s6:UInt64s3:mod", FAM_UINT64, op::MOD),
    ("s6:UInt64s4:land", FAM_UINT64, op::AND),
    ("s6:UInt64s3:lor", FAM_UINT64, op::OR),
    ("s6:UInt64s3:xor", FAM_UINT64, op::XOR),
    ("s6:UInt64s10:complement", FAM_UINT64, op::NOT),
    ("s6:UInt64s3:neg", FAM_UINT64, op::NEG),
    ("s6:UInt64s9:shiftLeft", FAM_UINT64, op::SHL),
    ("s6:UInt64s10:shiftRight", FAM_UINT64, op::SHR),
    ("s6:UInt64s5:ofNat", FAM_UINT64, op::OF_NAT),
    ("s6:UInt64s5:toNat", FAM_UINT64, op::TO_NAT),
];

pub(crate) fn is_candidate(name: &str) -> bool {
    // Cheap prefix reject: this runs over every interned name at load.
    if !(name.starts_with("s6:BitVecs")
        || name.starts_with("s5:UInt8s")
        || name.starts_with("s6:UInt16s")
        || name.starts_with("s6:UInt32s")
        || name.starts_with("s6:UInt64s"))
    {
        return false;
    }
    SPECS.iter().any(|(spec, _, _)| *spec == name)
}

/// A literal below `2^64` as `u128`; `None` above that (only-accept).
pub(super) fn natlit_u128(n: crate::arena::lit::NatLit) -> Option<u128> {
    n.to_u64().map(u128::from)
}

/// `n % (mask + 1)` for `mask = 2^w - 1`, `w <= 64`, from the low bytes
/// only, so a huge `ofNat` argument never materialises a giant major.
pub(super) fn natlit_mod_mask(n: crate::arena::lit::NatLit, mask: u128) -> u128 {
    if let Some(v) = n.to_u64() {
        return u128::from(v) & mask;
    }
    let bytes = n.as_big().to_bytes_le();
    let mut buf = [0u8; 8];
    let take = bytes.len().min(8);
    buf[..take].copy_from_slice(&bytes[..take]);
    u128::from(u64::from_le_bytes(buf)) & mask
}

/// `n % m` for small `m` (shift-count residue).
pub(super) fn natlit_mod_u64(n: crate::arena::lit::NatLit, m: u64) -> u64 {
    if m == 0 {
        return 0;
    }
    if let Some(v) = n.to_u64() {
        return v % m;
    }
    use num_traits::ToPrimitive;
    (n.as_big() % m).to_u64().unwrap_or(0)
}

pub(super) fn spec_of(name: &str) -> Option<(u8, u8)> {
    SPECS
        .iter()
        .find(|(spec, _, _)| *spec == name)
        .map(|(_, family, op)| (*family, *op))
}

fn env_flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| v != "0" && !v.is_empty())
}

pub(super) fn bv_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("AITP_BV").map_or(true, |v| v != "0"))
}

pub(super) fn bv_shadow() -> bool {
    use std::sync::OnceLock;
    static SHADOW: OnceLock<bool> = OnceLock::new();
    *SHADOW.get_or_init(|| env_flag("AITP_BV_SHADOW"))
}

pub(super) fn bv_debug() -> bool {
    use std::sync::OnceLock;
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| env_flag("AITP_BV_DEBUG"))
}

pub(crate) static BV_ACCEL: AtomicU64 = AtomicU64::new(0);
pub(crate) static BV_SHADOW_CHECKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static BV_SHADOW_MISMATCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bv_counters() -> (u64, u64, u64) {
    (
        BV_ACCEL.load(Relaxed),
        BV_SHADOW_CHECKED.load(Relaxed),
        BV_SHADOW_MISMATCH.load(Relaxed),
    )
}

/// 4096-bit Bloom filter over verified operation names, rejecting ordinary
/// applications before touching `fast_consts` in the whnf loop.
pub(super) fn bloom_bit(name: Name) -> (usize, u64) {
    let h = u64::from(name.raw()).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let bit = (h >> 52) as usize;
    (bit >> 6, 1u64 << (bit & 63))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BvResult {
    Value(u128),
    Bool(bool),
    Nat(u128),
}

/// Folded semantics. `a`/`b` are operand projections, already checked
/// `< 2^w` by the caller (shift amounts excepted: `b` is then the raw
/// shift count, possibly huge, and is capped here so no giant `Nat`
/// major premise is ever materialised). `w <= 64`.
pub(super) fn compute(op: u8, variant: u8, w: u32, a: u128, b: u128) -> BvResult {
    let mask: u128 = if w >= 64 { u64::MAX as u128 } else { (1u128 << w) - 1 };
    let modulus = mask + 1;
    let signed = |x: u128| -> i128 {
        if w == 0 {
            0
        } else if x >> (w - 1) & 1 == 1 {
            x as i128 - modulus as i128
        } else {
            x as i128
        }
    };
    let shift = if variant & V_SHIFT_MOD_W != 0 && w > 0 {
        (b % u128::from(w)) as u32
    } else if b > 128 {
        129
    } else {
        b as u32
    };
    match op {
        op::ADD => BvResult::Value((a + b) & mask),
        op::SUB => BvResult::Value(a.wrapping_sub(b) & mask),
        op::MUL => BvResult::Value((a * b) & mask),
        op::DIV => BvResult::Value(if b == 0 { 0 } else { a / b }),
        op::MOD => BvResult::Value(if b == 0 { a } else { a % b }),
        op::AND => BvResult::Value(a & b),
        op::OR => BvResult::Value(a | b),
        op::XOR => BvResult::Value(a ^ b),
        op::NOT => BvResult::Value(!a & mask),
        op::NEG => BvResult::Value(a.wrapping_neg() & mask),
        op::SHL => BvResult::Value(if shift >= 128 { 0 } else { (a << shift) & mask }),
        op::SHR => BvResult::Value(if shift >= 128 { 0 } else { a >> shift }),
        op::SSHR => {
            let s = signed(a);
            let r = if shift >= 127 {
                if s < 0 { mask } else { 0 }
            } else {
                ((s >> shift) as u128) & mask
            };
            BvResult::Value(r)
        }
        op::ULT => BvResult::Bool(a < b),
        op::ULE => BvResult::Bool(a <= b),
        op::SLT => BvResult::Bool(signed(a) < signed(b)),
        op::SLE => BvResult::Bool(signed(a) <= signed(b)),
        op::TO_NAT => BvResult::Nat(a),
        _ => BvResult::Value(a & mask),
    }
}

impl Kernel {
    /// The candidate `(family, op, variant)` whose name and type signature
    /// match, before checking the definition body. The variant records
    /// whether a shift amount is a `Nat` (rather than a family value), as
    /// read off the signature.
    pub(super) fn bv_signature_ok(&self, name: &Name) -> Option<(u8, u8, u8)> {
        let (family, op) = spec_of(name.as_str())?;
        let decl = self.visible_constant(name)?;
        if decl.value.is_none()
            || !decl.params.is_empty()
            || !self.has_nat()
            || self.unsafe_constants.contains(name)
            || self.partial_constants.contains(name)
        {
            return None;
        }
        // Telescope of Pi domains and the result, as arena nodes.
        let mut domains = Vec::new();
        let mut cur = decl.ty;
        while let Node::Pi(dom, body) = self.arena.get(cur) {
            domains.push(dom);
            cur = body;
        }
        let is_const = |id, expected: &str| {
            matches!(&self.arena.get(id), Node::Const(n, ls) if n.as_str() == expected && ls.is_empty())
        };
        // `BitVec #k` where `#k` is the width binder `k` binders out.
        let is_bitvec = |id, k: usize| {
            let Node::App(head, arg) = self.arena.get(id) else {
                return false;
            };
            is_const(head, "s6:BitVec")
                && matches!(self.arena.get(arg), Node::Bvar(j) if j == k)
        };
        let ty = family_type_name(family);
        let is_value = |id, k: usize| {
            if family == FAM_BITVEC {
                is_bitvec(id, k)
            } else {
                is_const(id, ty)
            }
        };
        let binary = matches!(
            op,
            op::ADD
                | op::SUB
                | op::MUL
                | op::DIV
                | op::MOD
                | op::AND
                | op::OR
                | op::XOR
                | op::ULT
                | op::ULE
                | op::SLT
                | op::SLE
        );
        let shift = matches!(op, op::SHL | op::SHR | op::SSHR);
        let mut variant = 0u8;
        let ok = if family == FAM_BITVEC {
            // (w : Nat) first, then operands; width is `#0` in the first
            // operand domain, `#1` in the second, `#2` in the result.
            if domains.is_empty() || !is_const(domains[0], super::literal::NAT) {
                return None;
            }
            if binary || shift {
                if domains.len() != 3 || !is_value(domains[1], 0) {
                    return None;
                }
                if shift && is_const(domains[2], super::literal::NAT) {
                    variant |= V_SHIFT_NAT;
                } else if !is_value(domains[2], 1) {
                    return None;
                }
                if matches!(op, op::ULT | op::ULE | op::SLT | op::SLE) {
                    is_const(cur, "s4:Bool")
                } else {
                    is_value(cur, 2)
                }
            } else if op == op::OF_NAT {
                domains.len() == 2
                    && is_const(domains[1], super::literal::NAT)
                    && is_value(cur, 1)
            } else {
                // not / neg / toNat
                domains.len() == 2
                    && is_value(domains[1], 0)
                    && if op == op::TO_NAT {
                        is_const(cur, super::literal::NAT)
                    } else {
                        is_value(cur, 1)
                    }
            }
        } else if binary || shift {
            if domains.len() != 2 || !is_value(domains[0], 0) {
                return None;
            }
            if shift && is_const(domains[1], super::literal::NAT) {
                variant |= V_SHIFT_NAT;
            } else if !is_value(domains[1], 0) {
                return None;
            }
            is_value(cur, 0)
        } else if op == op::OF_NAT {
            domains.len() == 1
                && is_const(domains[0], super::literal::NAT)
                && is_value(cur, 0)
        } else {
            domains.len() == 1
                && is_value(domains[0], 0)
                && if op == op::TO_NAT {
                    is_const(cur, super::literal::NAT)
                } else {
                    is_value(cur, 0)
                }
        };
        ok.then_some((family, op, variant))
    }

    /// Eta/proof-field shape of the family's value type and of `Fin`:
    /// a value is determined up to definitional equality by its `toNat`
    /// projection. Required before `ofNat` (and hence value ops) verify.
    pub(super) fn bv_structure_ok(&mut self, family: u8) -> bool {
        let fin = Name::new("s3:Fin");
        let fin_mk = Name::new("s3:Fins2:mk");
        let check = |k: &mut Self, ty: Name, mk: Name, params: usize, fields: usize| {
            k.structures.get(&ty).is_some_and(|s| {
                s.ctor == mk && s.num_params == params && s.fields == fields && s.eta
            })
        };
        if !check(self, fin, fin_mk, 1, 2)
            || self.ensure_proof_fields(fin_mk) != Some(&[false, true][..])
        {
            if bv_debug() {
                eprintln!(
                    "[bv] Fin shape: structure={:?} proof_fields={:?}",
                    self.structures.get(&fin).map(|s| (s.ctor.as_str(), s.num_params, s.fields, s.eta)),
                    self.ensure_proof_fields(fin_mk)
                );
            }
            return false;
        }
        let ty = Name::new(family_type_name(family));
        let mk = Name::new(family_mk_name(family));
        let params = usize::from(family == FAM_BITVEC);
        if bv_debug() {
            eprintln!(
                "[bv] family {family} shape: structure={:?} proof_fields={:?}",
                self.structures.get(&ty).map(|s| (s.ctor.as_str(), s.num_params, s.fields, s.eta)),
                self.ensure_proof_fields(mk)
            );
        }
        check(self, ty, mk, params, 1)
            && self.ensure_proof_fields(mk) == Some(&[false][..])
            && (family == FAM_BITVEC
                || check(
                    self,
                    Name::new("s6:BitVec"),
                    Name::new("s6:BitVecs5:ofFin"),
                    1,
                    1,
                ))
    }

    /// Attempt verification of a candidate constant at registration;
    /// on success record it in `local_fast`, the Bloom filter, the variant
    /// table and (for `ofNat`) the family mask.
    pub(super) fn maybe_verify_bv(&mut self, name: Name) {
        if !bv_enabled() || spec_of(name.as_str()).is_none() {
            return;
        }
        let idx = name.raw() as usize;
        if self
            .local_fast
            .get(idx)
            .is_some_and(|fc| fc.bv_op() != 0)
        {
            return;
        }
        let outcome = self
            .bv_signature_ok(&name)
            .and_then(|(family, op, variant)| {
                self.hc_verify_bv_op(name, family, op, variant)
                    .map(|variant| (family, op, variant))
            });
        if bv_debug() {
            match outcome {
                Some((family, op, variant)) => {
                    eprintln!("[bv] verified {} family={family} op={op} variant={variant}", name.as_str())
                }
                None => eprintln!("[bv] not verified {}", name.as_str()),
            }
        }
        let Some((family, op, variant)) = outcome else {
            return;
        };
        let code = bv_code(family, op);
        self.bv_variants[code as usize >> 5][code as usize & 31] = variant;
        let (word, bit) = bloom_bit(name);
        self.bv_bloom[word >> 5][word & 31] |= bit;
        if op == op::OF_NAT {
            self.bv_ofnat_mask |= 1u8 << family;
        }
        if idx < self.local_fast.len() {
            self.local_fast[idx].set_bv_op(code);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_folds() {
        assert_eq!(compute(op::ADD, 0, 8, 200, 100), BvResult::Value(44));
        assert_eq!(compute(op::SUB, 0, 8, 3, 5), BvResult::Value(254));
        assert_eq!(compute(op::MUL, 0, 64, u64::MAX as u128, 2), BvResult::Value(u64::MAX as u128 - 1));
        assert_eq!(compute(op::SHL, 0, 8, 1, 1000), BvResult::Value(0));
        assert_eq!(compute(op::SHL, V_SHIFT_MOD_W, 8, 1, 9), BvResult::Value(2));
        assert_eq!(compute(op::SHR, 0, 8, 128, 1000), BvResult::Value(0));
        assert_eq!(compute(op::SSHR, 0, 8, 128, 1), BvResult::Value(192));
        assert_eq!(compute(op::SSHR, 0, 8, 128, 1000), BvResult::Value(255));
        assert_eq!(compute(op::NOT, 0, 8, 0x0f, 0), BvResult::Value(0xf0));
        assert_eq!(compute(op::NEG, 0, 8, 0, 0), BvResult::Value(0));
        assert_eq!(compute(op::DIV, 0, 8, 7, 0), BvResult::Value(0));
        assert_eq!(compute(op::MOD, 0, 8, 7, 0), BvResult::Value(7));
        assert_eq!(compute(op::SLT, 0, 8, 128, 1), BvResult::Bool(true));
        assert_eq!(compute(op::ULT, 0, 8, 128, 1), BvResult::Bool(false));
        assert_eq!(compute(op::ADD, 0, 0, 0, 0), BvResult::Value(0));
    }


    #[test]
    fn hostile_bitvec_add_does_not_verify() {
        use crate::arena::{
            expr::Node,
            level::{Levels, Univ},
            name::Params,
        };
        let mut k = Kernel::default();
        k.refuel();
        let sort = k.intern(Node::Sort(Univ::ONE));
        k.register(Name::new("s3:Nat"), Params::EMPTY, sort, None, false, false);
        k.canonical_nat = true;
        let nat = k.intern(Node::Const(Name::new("s3:Nat"), Levels::empty()));
        // BitVec : Nat -> Type
        let bv_ty = k.intern(Node::Pi(nat, sort));
        k.register(Name::new("s6:BitVec"), Params::EMPTY, bv_ty, None, false, false);
        let bv = k.intern(Node::Const(Name::new("s6:BitVec"), Levels::empty()));
        let bvar = |k: &mut Kernel, j: usize| k.intern(Node::Bvar(j));
        let w0 = bvar(&mut k, 0);
        let bv0 = k.intern(Node::App(bv, w0));
        let w1 = bvar(&mut k, 1);
        let bv1 = k.intern(Node::App(bv, w1));
        let w2 = bvar(&mut k, 2);
        let bv2 = k.intern(Node::App(bv, w2));
        // (w : Nat) -> BitVec w -> BitVec w -> BitVec w
        let inner = k.intern(Node::Pi(bv1, bv2));
        let inner = k.intern(Node::Pi(bv0, inner));
        let add_ty = k.intern(Node::Pi(nat, inner));
        // Hostile body: `fun _ _ y => y`.
        let y = bvar(&mut k, 0);
        let body = k.intern(Node::Lam(bv0, y));
        let body = k.intern(Node::Lam(bv0, body));
        let body = k.intern(Node::Lam(nat, body));
        let name = Name::new("s6:BitVecs3:add");
        k.register(name, Params::EMPTY, add_ty, Some(body), true, false);
        let idx = name.raw() as usize;
        assert_eq!(k.local_fast[idx].bv_op(), 0);
        assert!(k.bv_bloom.iter().flatten().all(|word| *word == 0));
    }

    #[test]
    fn specs_are_unique() {
        for (i, a) in SPECS.iter().enumerate() {
            assert!(!SPECS[..i].iter().any(|b| b.0 == a.0), "{}", a.0);
            assert_eq!(spec_of(a.0), Some((a.1, a.2)));
        }
    }
}
