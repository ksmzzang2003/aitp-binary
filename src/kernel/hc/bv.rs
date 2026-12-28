//! Verification and native reduction of `BitVec`/`UIntN` operations.
//! See `kernel::bitvec` for the discipline.

use super::*;
use crate::kernel::bitvec::{
    self, BV_ACCEL, BV_SHADOW_CHECKED, BV_SHADOW_MISMATCH, BvResult, FAM_BITVEC, V_SHIFT_MOD_W,
    V_SHIFT_NAT, bloom_bit, bv_code, bv_debug, bv_enabled, bv_shadow, compute, family_of_nat_name,
    family_type_name, family_width, op,
};
use std::sync::atomic::Ordering::Relaxed;

impl Kernel {
    fn bv_const(&mut self, name: &str) -> V {
        self.h_v(Const(Name::new(name), Levels::EMPTY))
    }

    fn bv_nat2(&mut self, name: &str, x: V, y: V) -> V {
        let f = self.bv_const(name);
        self.h_apps(f, &[x, y])
    }

    /// The `toNat` projection chain of a family value, as a term:
    /// `Proj Fin 0 (Proj BitVec 0 x)`, with an extra `Proj UIntN 0` inside
    /// for the `UInt` families.
    fn bv_to_nat_proj(&mut self, family: u8, x: V) -> V {
        let inner = if family == FAM_BITVEC {
            x
        } else {
            self.h_v(Proj(Name::new(family_type_name(family)), 0, x))
        };
        let fin = self.h_v(Proj(Name::new("s6:BitVec"), 0, inner));
        self.h_v(Proj(Name::new("s3:Fin"), 0, fin))
    }

    /// Verify a candidate operation against its defining equation on eigen
    /// variables. Returns the variant (shift-amount kind from the signature,
    /// plus `V_SHIFT_MOD_W` if that is the equation that held).
    pub(in crate::kernel) fn hc_verify_bv_op(
        &mut self,
        name: Name,
        family: u8,
        op_code: u8,
        variant: u8,
    ) -> Option<u8> {
        if op_code == op::OF_NAT && !self.bv_structure_ok(family) {
            if bv_debug() {
                eprintln!("[bv] structure check failed for {}", name.as_str());
            }
            return None;
        }
        // Value ops also need the eta shape, but they are gated at
        // reduction time on `ofNat` having verified (which checks it).
        self.with_own_heap(|k| {
            k.hc_begin();
            k.hc.budget = k.hc.steps.saturating_add(65_536);
            let saved_limit = k.order_limit.take();
            let ok = k.hc_verify_bv_op_inner(name, family, op_code, variant);
            k.order_limit = saved_limit;
            ok
        })
    }

    fn hc_verify_bv_op_inner(
        &mut self,
        name: Name,
        family: u8,
        op_code: u8,
        variant: u8,
    ) -> Option<u8> {
        let nat_ty = self.bv_const(super::super::literal::NAT);
        let f = self.h_v(Const(name, Levels::EMPTY));
        // Width: eigen for BitVec, literal for UIntN.
        let (w_arg, w_val, modulus) = if family == FAM_BITVEC {
            let w = self.h_eigen(nat_ty, 0);
            let two = self.h_v(Nat(NatLit::from_u64(2)));
            let modulus = self.bv_nat2("s3:Nats3:pow", two, w);
            (Some(w), w, modulus)
        } else {
            let width = u64::from(family_width(family)?);
            let w_val = self.h_v(Nat(NatLit::from_u64(width)));
            let modulus = self.h_v(Nat(NatLit::from_big(num_bigint::BigUint::from(1u128 << width))));
            (None, w_val, modulus)
        };
        let value_ty = if family == FAM_BITVEC {
            let bv = self.bv_const("s6:BitVec");
            self.h_app(bv, w_val)
        } else {
            self.bv_const(family_type_name(family))
        };
        let top = |k: &Self, v: V| k.h_top(v);
        let x = self.h_eigen(value_ty, top(self, w_val));
        let a = self.bv_to_nat_proj(family, x);
        let binary = matches!(
            op_code,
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
                | op::SHL
                | op::SHR
                | op::SSHR
        );
        let (y, b, s) = if binary {
            if variant & V_SHIFT_NAT != 0 {
                let n = self.h_eigen(nat_ty, top(self, x));
                (n, n, n)
            } else {
                let y = self.h_eigen(value_ty, top(self, x));
                let b = self.bv_to_nat_proj(family, y);
                (y, b, b)
            }
        } else {
            (x, a, a)
        };
        let n = if op_code == op::OF_NAT {
            self.h_eigen(nat_ty, top(self, w_val))
        } else {
            a
        };
        // The application under test.
        let mut args: Vec<V> = Vec::new();
        if let Some(w) = w_arg {
            args.push(w);
        }
        if op_code == op::OF_NAT {
            args.push(n);
        } else {
            args.push(x);
            if binary {
                args.push(y);
            }
        }
        let applied = self.h_apps(f, &args);
        let lhs = if matches!(op_code, op::ULT | op::ULE | op::SLT | op::SLE | op::TO_NAT) {
            applied
        } else {
            self.bv_to_nat_proj(family, applied)
        };
        // Candidate right-hand sides, each with the variant it implies.
        // All candidates for an operation agree on literal operands in
        // range, so `compute` needs only the shift-mod bit.
        let m = modulus;
        let mut candidates: Vec<(V, u8)> = Vec::new();
        let push = |candidates: &mut Vec<(V, u8)>, v: V| candidates.push((v, variant));
        match op_code {
            op::ADD => {
                let t = self.bv_nat2("s3:Nats3:add", a, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::SUB => {
                let t = self.bv_nat2("s3:Nats3:add", m, a);
                let t = self.bv_nat2("s3:Nats3:sub", t, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
                let t = self.bv_nat2("s3:Nats3:sub", m, b);
                let t = self.bv_nat2("s3:Nats3:add", t, a);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
                let t = self.bv_nat2("s3:Nats3:sub", m, b);
                let t = self.bv_nat2("s3:Nats3:add", a, t);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::MUL => {
                let t = self.bv_nat2("s3:Nats3:mul", a, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::DIV => {
                let t = self.bv_nat2("s3:Nats3:div", a, b);
                push(&mut candidates, t);
                let t = self.bv_nat2("s3:Nats3:div", a, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::MOD => {
                let t = self.bv_nat2("s3:Nats3:mod", a, b);
                push(&mut candidates, t);
                let t = self.bv_nat2("s3:Nats3:mod", a, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::AND | op::OR | op::XOR => {
                let nat_op = match op_code {
                    op::AND => "s3:Nats4:land",
                    op::OR => "s3:Nats3:lor",
                    _ => "s3:Nats3:xor",
                };
                let t = self.bv_nat2(nat_op, a, b);
                push(&mut candidates, t);
                let t = self.bv_nat2(nat_op, a, b);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::NOT => {
                let one = self.h_v(Nat(NatLit::from_u64(1)));
                let t = self.bv_nat2("s3:Nats3:sub", m, one);
                let t = self.bv_nat2("s3:Nats3:sub", t, a);
                push(&mut candidates, t);
                let one = self.h_v(Nat(NatLit::from_u64(1)));
                let t = self.bv_nat2("s3:Nats3:sub", m, one);
                let t = self.bv_nat2("s3:Nats3:xor", t, a);
                push(&mut candidates, t);
            }
            op::NEG => {
                let t = self.bv_nat2("s3:Nats3:sub", m, a);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::SHL => {
                let t = self.bv_nat2("s3:Nats9:shiftLeft", a, s);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
                let sm = self.bv_nat2("s3:Nats3:mod", s, w_val);
                let t = self.bv_nat2("s3:Nats9:shiftLeft", a, sm);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                candidates.push((t, variant | V_SHIFT_MOD_W));
            }
            op::SHR => {
                let t = self.bv_nat2("s3:Nats10:shiftRight", a, s);
                push(&mut candidates, t);
                let sm = self.bv_nat2("s3:Nats3:mod", s, w_val);
                let t = self.bv_nat2("s3:Nats10:shiftRight", a, sm);
                candidates.push((t, variant | V_SHIFT_MOD_W));
                let t = self.bv_nat2("s3:Nats10:shiftRight", a, s);
                let t = self.bv_nat2("s3:Nats3:mod", t, m);
                push(&mut candidates, t);
            }
            op::SSHR => {
                let t = self.bv_nat2("s3:Nats10:shiftRight", a, s);
                push(&mut candidates, t);
                // Arithmetic shift via biased logical shift:
                // ((x + 2^(w-1)) >>> s) - (2^(w-1) >>> s), as BitVec ops.
                // Only sound to fold if add/ushiftRight/sub verified, which
                // the caller checks through `bv_dep_verified`.
                if self.bv_dep_verified(family, op::ADD)
                    && self.bv_dep_verified(family, op::SHR)
                    && self.bv_dep_verified(family, op::SUB)
                    && self.bv_dep_verified(family, op::OF_NAT)
                {
                    let one = self.h_v(Nat(NatLit::from_u64(1)));
                    let wm1 = self.bv_nat2("s3:Nats3:sub", w_val, one);
                    let two = self.h_v(Nat(NatLit::from_u64(2)));
                    let half = self.bv_nat2("s3:Nats3:pow", two, wm1);
                    let of_nat = self.bv_const(family_of_nat_name(family));
                    let half_bv = if family == FAM_BITVEC {
                        self.h_apps(of_nat, &[w_val, half])
                    } else {
                        self.h_app(of_nat, half)
                    };
                    let add = self.bv_const("s6:BitVecs3:add");
                    let biased = self.h_apps(add, &[w_val, x, half_bv]);
                    let ushr = self.bv_const("s6:BitVecs11:ushiftRight");
                    let shifted = self.h_apps(ushr, &[w_val, biased, s]);
                    let half_shifted_nat = self.bv_nat2("s3:Nats10:shiftRight", half, s);
                    let half_shifted = if family == FAM_BITVEC {
                        self.h_apps(of_nat, &[w_val, half_shifted_nat])
                    } else {
                        self.h_app(of_nat, half_shifted_nat)
                    };
                    let sub = self.bv_const("s6:BitVecs3:sub");
                    let t = self.h_apps(sub, &[w_val, shifted, half_shifted]);
                    let t = self.bv_to_nat_proj(family, t);
                    push(&mut candidates, t);
                }
            }
            op::ULT | op::ULE => {
                if op_code == op::ULT {
                    let succ = self.bv_const(super::super::literal::NAT_SUCC);
                    let sa = self.h_app(succ, a);
                    let t = self.bv_nat2("s3:Nats3:ble", sa, b);
                    push(&mut candidates, t);
                } else {
                    let t = self.bv_nat2("s3:Nats3:ble", a, b);
                    push(&mut candidates, t);
                }
                // `decide (a < b)` / `decide (a ≤ b)` spelled out.
                let (rel, inst, dec) = if op_code == op::ULT {
                    ("s2:LTs2:lt", "s9:instLTNat", "s3:Nats5:decLt")
                } else {
                    ("s2:LEs2:le", "s9:instLENat", "s3:Nats5:decLe")
                };
                let nat = self.bv_const(super::super::literal::NAT);
                let inst = self.bv_const(inst);
                let rel_f = self.bv_const(rel);
                let prop = self.h_apps(rel_f, &[nat, inst, a, b]);
                let dec_f = self.bv_const(dec);
                let inst_dec = self.h_apps(dec_f, &[a, b]);
                let decide = self.bv_const("s9:Decidables6:decide");
                let t = self.h_apps(decide, &[prop, inst_dec]);
                push(&mut candidates, t);
            }
            op::SLT | op::SLE => {
                // Bias by 2^(w-1): signed order as unsigned order.
                let one = self.h_v(Nat(NatLit::from_u64(1)));
                let wm1 = self.bv_nat2("s3:Nats3:sub", w_val, one);
                let two = self.h_v(Nat(NatLit::from_u64(2)));
                let half = self.bv_nat2("s3:Nats3:pow", two, wm1);
                let ba = self.bv_nat2("s3:Nats3:add", a, half);
                let ba = self.bv_nat2("s3:Nats3:mod", ba, m);
                let bb = self.bv_nat2("s3:Nats3:add", b, half);
                let bb = self.bv_nat2("s3:Nats3:mod", bb, m);
                if op_code == op::SLT {
                    let succ = self.bv_const(super::super::literal::NAT_SUCC);
                    let sba = self.h_app(succ, ba);
                    let t = self.bv_nat2("s3:Nats3:ble", sba, bb);
                    push(&mut candidates, t);
                } else {
                    let t = self.bv_nat2("s3:Nats3:ble", ba, bb);
                    push(&mut candidates, t);
                }
                // Signed order as biased unsigned order, through the
                // family's own add/ult/ule (verified separately).
                let dep = if op_code == op::SLT { op::ULT } else { op::ULE };
                if family == FAM_BITVEC
                    && self.bv_dep_verified(family, op::ADD)
                    && self.bv_dep_verified(family, dep)
                    && self.bv_dep_verified(family, op::OF_NAT)
                {
                    let of_nat = self.bv_const(family_of_nat_name(family));
                    let half_bv = self.h_apps(of_nat, &[w_val, half]);
                    let add = self.bv_const("s6:BitVecs3:add");
                    let bx = self.h_apps(add, &[w_val, x, half_bv]);
                    let by = self.h_apps(add, &[w_val, y, half_bv]);
                    let cmp = self.bv_const(if op_code == op::SLT {
                        "s6:BitVecs3:ult"
                    } else {
                        "s6:BitVecs3:ule"
                    });
                    let t = self.h_apps(cmp, &[w_val, bx, by]);
                    push(&mut candidates, t);
                }
            }
            op::OF_NAT => {
                let t = self.bv_nat2("s3:Nats3:mod", n, m);
                push(&mut candidates, t);
            }
            op::TO_NAT => push(&mut candidates, a),
            _ => return None,
        }
        for (rhs, variant) in candidates {
            match self.h_eq(lhs, rhs) {
                Ok(true) => return Some(variant),
                Ok(false) | Err(_) => continue,
            }
        }
        None
    }

    /// Whether the family's operation `dep` has already verified (its
    /// `bv_op` is recorded), for candidates stated through other ops.
    fn bv_dep_verified(&self, family: u8, dep: u8) -> bool {
        let code = bv_code(family, dep);
        bitvec::SPECS
            .iter()
            .find(|(_, f, o)| *f == family && *o == dep)
            .is_some_and(|(spec, _, _)| {
                self.local_fast
                    .get(Name::new(spec).raw() as usize)
                    .is_some_and(|fc| fc.bv_op() == code)
            })
    }

    /// The literal `toNat` projection of a family value, if it reduces to
    /// one below `2^64`.
    fn h_bv_operand(&mut self, family: u8, x: V) -> R<Option<u128>> {
        if matches!(self.h_node(x), Local(..)) || self.h_top(x) != 0 {
            // Open operand: extraction would unfold definition trees only
            // to get stuck; closed literal operands are the foldable case.
            return Ok(None);
        }
        let proj = self.bv_to_nat_proj(family, x);
        // Not `h_number`: its fast-evaluator shortcut is for `Nat` terms,
        // and this projection chain must reduce through the heap so the
        // value is the one the verified equation speaks about.
        let wh = self.h_whnf(proj)?;
        let n = match self.h_node(wh) {
            Nat(k) => k,
            Const(k, _) if k == self.hc_names().zero => NatLit::ZERO,
            _ => return Ok(None),
        };
        Ok(bitvec::natlit_u128(n))
    }

    /// Native reduction of a verified `BitVec`/`UIntN` application `v`
    /// (head `n`, `len` arguments), or `None` to keep the ordinary path.
    pub(super) fn h_reduce_bv(&mut self, v: V, n: Name, len: u32) -> R<Option<V>> {
        if !bv_enabled() || len == 0 || len > 3 {
            return Ok(None);
        }
        let (word, bit) = bloom_bit(n);
        if self.bv_bloom[word >> 5][word & 31] & bit == 0 {
            return Ok(None);
        }
        let Some(code) = self.fast_const(n).map(|fc| fc.bv_op()).filter(|c| *c != 0) else {
            return Ok(None);
        };
        let family = code >> 5;
        let op_code = code & 31;
        let variant = self.bv_variants[code as usize >> 5][code as usize & 31];
        let args: Vec<V> = self.h_slice(v).to_vec();
        // Width and operand positions.
        let (w, rest): (u32, &[V]) = if family == FAM_BITVEC {
            if args.is_empty() {
                return Ok(None);
            }
            let Some(width) = self.h_number(args[0])? else {
                return Ok(None);
            };
            let Some(width) = width.to_u64().filter(|w| *w <= 64) else {
                return Ok(None);
            };
            (width as u32, &args[1..])
        } else {
            (family_width(family).unwrap_or(0), &args[..])
        };
        let mask: u128 = if w >= 64 { u64::MAX as u128 } else { (1u128 << w) - 1 };
        let result: BvResult = if op_code == op::OF_NAT {
            if rest.len() != 1 {
                return Ok(None);
            }
            let Some(nat) = self.h_number(rest[0])? else {
                return Ok(None);
            };
            if nat.bits() <= u64::from(w) {
                // Already folded; let the ordinary path expose the ctor.
                return Ok(None);
            }
            BvResult::Value(bitvec::natlit_mod_mask(nat, mask))
        } else {
            if rest.is_empty() || rest.len() > 2 {
                return Ok(None);
            }
            let Some(a) = self.h_bv_operand(family, rest[0])? else {
                return Ok(None);
            };
            if a > mask {
                return Ok(None);
            }
            let b: u128 = if rest.len() == 2 {
                if variant & V_SHIFT_NAT != 0 {
                    let Some(s) = self.h_number(rest[1])? else {
                        return Ok(None);
                    };
                    // Cap huge shift counts; with mod-width semantics the
                    // exact residue is what matters.
                    if variant & V_SHIFT_MOD_W != 0 && w > 0 {
                        bitvec::natlit_mod_u64(s, u64::from(w)) as u128
                    } else {
                        bitvec::natlit_u128(s).unwrap_or(u128::MAX)
                    }
                } else {
                    let Some(b) = self.h_bv_operand(family, rest[1])? else {
                        return Ok(None);
                    };
                    if b > mask && !matches!(op_code, op::ULT | op::ULE | op::SLT | op::SLE) {
                        return Ok(None);
                    }
                    b
                }
            } else {
                0
            };
            compute(op_code, variant, w, a, b)
        };
        // Construct the folded result.
        let folded = match result {
            BvResult::Value(r) => {
                if self.bv_ofnat_mask & (1u8 << family) == 0 {
                    return Ok(None);
                }
                let of_nat_name = Name::new(family_of_nat_name(family));
                let Some(fc) = self.fast_const(of_nat_name) else {
                    return Ok(None);
                };
                if self.order_limit.is_some_and(|limit| fc.order >= limit) {
                    return Ok(None);
                }
                let of_nat = self.h_v(Const(of_nat_name, Levels::EMPTY));
                let lit = self.h_v(Nat(NatLit::from_u64(r as u64)));
                if family == FAM_BITVEC {
                    self.h_apps(of_nat, &[args[0], lit])
                } else {
                    self.h_app(of_nat, lit)
                }
            }
            BvResult::Bool(b) => self.h_boolean(b)?,
            BvResult::Nat(r) => self.h_v(Nat(NatLit::from_u64(r as u64))),
        };
        // Return the constructor form, not the `ofNat` application:
        // consumers of a weak-head form (projections, iota, congruence)
        // expect the constructor, as ordinary unfolding would give.
        let folded = if matches!(result, BvResult::Value(_)) {
            self.h_whnf(folded)?
        } else {
            folded
        };
        BV_ACCEL.fetch_add(1, Relaxed);
        if bv_debug() {
            eprintln!("[bv] accel {} w={w} -> {result:?}", n.as_str());
        }
        if bv_shadow() {
            if let Some(existing) = self.h_bv_shadow(v, family, result)? {
                return Ok(Some(existing));
            }
        }
        let _ = bv_code(family, op_code);
        Ok(Some(folded))
    }

    /// Shadow check: reduce `v` through the ordinary delta path and
    /// compare with the accelerated `result`. `Some(existing)` on
    /// mismatch (the caller falls back to it), `None` on agreement or
    /// when the ordinary path cannot decide.
    fn h_bv_shadow(&mut self, v: V, family: u8, result: BvResult) -> R<Option<V>> {
        let delta = self.h_delta(v, "whnf")?;
        if delta == v {
            return Ok(None);
        }
        let wh = self.h_whnf(delta)?;
        let actual: Option<BvResult> = match result {
            BvResult::Value(_) => self
                .h_bv_operand(family, wh)?
                .map(BvResult::Value),
            BvResult::Nat(_) => self
                .h_number(wh)?
                .and_then(bitvec::natlit_u128)
                .map(BvResult::Nat),
            BvResult::Bool(_) => {
                let names = self.hc_names();
                match self.h_node(self.h_head(wh)) {
                    Const(k, _) if k == names.yes => Some(BvResult::Bool(true)),
                    Const(k, _) if k == names.no => Some(BvResult::Bool(false)),
                    _ => None,
                }
            }
        };
        let Some(actual) = actual else {
            return Ok(None);
        };
        BV_SHADOW_CHECKED.fetch_add(1, Relaxed);
        if actual != result {
            BV_SHADOW_MISMATCH.fetch_add(1, Relaxed);
            eprintln!("[bv] shadow mismatch: accelerated {result:?}, ordinary {actual:?}");
            return Ok(Some(wh));
        }
        Ok(None)
    }
}
