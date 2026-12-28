use std::sync::Arc;
use super::{Kernel, recursor::Recursor};
use crate::{
    arena::{
        expr::{ExprId, Node},
        level::{LevelNode, Levels, Univ},
        name::Name,
    },
    error::{ErrKind, Error, Result},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InductiveFlags {
    pub is_impredicative: bool,
    pub is_k: bool,
    pub has_projections: bool,
    pub has_eta: bool,
    pub has_large_elim: bool,
}

#[derive(Clone)]
pub(crate) struct InductiveInfo {
    pub num_params: usize,
    pub ctors: Vec<(Name, usize)>,
    pub all: Vec<Name>,
    pub flags: Option<InductiveFlags>,
}

pub(crate) struct SimpleInductive {
    pub name: Name,
    pub params: Vec<Name>,
    pub ty: ExprId,
    pub num_params: usize,
    pub num_indices: usize,
    pub constructors: Vec<(Name, ExprId, usize)>,
    pub recursors: Vec<SimpleRecursor>,
    pub flags: Option<InductiveFlags>,
    pub is_unsafe: bool,
}

pub(crate) struct SimpleRecursor {
    pub name: Name,
    pub params: Vec<Name>,
    pub ty: ExprId,
    pub k: bool,
    pub num_minors: Option<usize>,
    pub rules: Vec<(Name, ExprId, usize)>,
}

struct Constructor {
    name: Name,
    term: ExprId,
    fields: Vec<ExprId>,
    indices: Vec<ExprId>,
    recursive: Vec<RecursiveField>,
}

struct RecursiveField {
    index: usize,
    domains: Vec<ExprId>,
    indices: Vec<ExprId>,
}

fn positive(level: Univ) -> bool {
    match level.node() {
        LevelNode::Succ(_) => true,
        LevelNode::Max(a, b) => positive(a) || positive(b),
        LevelNode::Imax(_, b) => positive(b),
        _ => false,
    }
}

/// A virtual expected recursor term: the plain-form type/rule the
/// construction below would intern, described without interning it.
/// `Lift(src, a1, c1, a2, c2)` is `lift_from(lift_from(src, a1, c1), a2, c2)`
/// (a zero amount is the identity); every other node mirrors the
/// corresponding `Node` the construction builds.
#[derive(Clone, Copy)]
enum VTerm {
    Exact(ExprId),
    Lift(ExprId, u32, u32, u32, u32),
    Bvar(u32),
    Sort(Univ),
    App(u32, u32),
    Pi(u32, u32),
    Lam(u32, u32),
}

fn v_push(nodes: &mut Vec<VTerm>, node: VTerm) -> u32 {
    nodes.push(node);
    (nodes.len() - 1) as u32
}

fn v_apply(nodes: &mut Vec<VTerm>, mut head: u32, args: &[u32]) -> u32 {
    for &arg in args {
        head = v_push(nodes, VTerm::App(head, arg));
    }
    head
}

/// Apply `head` to the variables `variables(depth, start, count)` would
/// intern: slot `s` is `Bvar(depth - s - 1)`, plus `lift` (the rule
/// construction lifts the whole recursive call, whose head is a constant
/// and whose arguments are exactly these variables).
fn v_apply_vars(
    nodes: &mut Vec<VTerm>,
    mut head: u32,
    depth: usize,
    start: usize,
    count: usize,
    lift: usize,
) -> u32 {
    for slot in start..start + count {
        let var = v_push(nodes, VTerm::Bvar((depth - slot - 1 + lift) as u32));
        head = v_push(nodes, VTerm::App(head, var));
    }
    head
}

fn v_bind(nodes: &mut Vec<VTerm>, domains: &[u32], mut body: u32, lambda: bool) -> u32 {
    for &domain in domains.iter().rev() {
        body = v_push(
            nodes,
            if lambda {
                VTerm::Lam(domain, body)
            } else {
                VTerm::Pi(domain, body)
            },
        );
    }
    body
}

impl Kernel {
    /// Strip `outParam`, `semiOutParam`, `optParam` and `autoParam` wrappers,
    /// like Lean's `Expr.consumeTypeAnnotations`: only the wrapper goes, the
    /// wrapped type is kept as written (its `let`s are not reduced).
    pub(super) fn erase_parameter_annotation(&mut self, mut term: ExprId) -> Result<ExprId> {
        loop {
            let (head, args) = self.spine(term, 0)?;
            let arity = match &self.arena.get(head) {
                Node::Const(name, _) => match name.as_str() {
                    "s8:outParam" | "s12:semiOutParam" => 1,
                    "s8:optParam" | "s9:autoParam" => 2,
                    _ => return Ok(term),
                },
                _ => return Ok(term),
            };
            if args.len() != arity {
                return Ok(term);
            }
            // `spine` lists arguments last first.
            term = args[arity - 1];
        }
    }

    pub(super) fn telescope(&self, mut ty: ExprId, count: usize) -> Result<(Vec<ExprId>, ExprId)> {
        let mut domains = Vec::new();
        for _ in 0..count {
            let Node::Pi(domain, body) = self.arena.get(ty) else {
                return Err(Error::new("invalid inductive telescope".into()));
            };
            domains.push(domain);
            ty = body;
        }
        Ok((domains, ty))
    }

    /// The telescope of an inductive type's type. As in Lean, the `params`
    /// leading binders must be syntactic `Pi`s (`get_params`), while indices
    /// may be exposed by unfolding (`check_inductive_types` whnfs the rest).
    pub(super) fn type_telescope(
        &mut self,
        mut ty: ExprId,
        params: usize,
        indices: usize,
    ) -> Result<(Vec<ExprId>, ExprId)> {
        let count = params + indices;
        let mut domains = Vec::new();
        while domains.len() < params {
            let Node::Pi(domain, body) = self.arena.get(ty) else {
                return Err(Error::new("invalid inductive telescope".into()));
            };
            domains.push(domain);
            ty = body;
        }
        loop {
            while domains.len() < count
                && let Node::Pi(domain, body) = self.arena.get(ty)
            {
                domains.push(domain);
                ty = body;
            }
            let reduced = self.whnf(ty, 0)?;
            if reduced == ty {
                break;
            }
            ty = reduced;
        }
        if domains.len() != count {
            return Err(Error::new("invalid inductive telescope".into()));
        }
        Ok((domains, ty))
    }

    pub(super) fn bind(&mut self, domains: &[ExprId], mut body: ExprId, lambda: bool) -> ExprId {
        for &domain in domains.iter().rev() {
            body = self.intern(if lambda {
                Node::Lam(domain, body)
            } else {
                Node::Pi(domain, body)
            });
        }
        body
    }

    pub(super) fn variables(&mut self, depth: usize, start: usize, count: usize) -> Vec<ExprId> {
        (start..start + count)
            .map(|slot| self.intern(Node::Bvar(depth - slot - 1)))
            .collect()
    }

    pub(super) fn apply(
        &mut self,
        mut head: ExprId,
        args: impl IntoIterator<Item = ExprId>,
    ) -> ExprId {
        for arg in args {
            head = self.intern(Node::App(head, arg));
        }
        head
    }

    pub(super) fn mentions(&mut self, root: ExprId, name: &Name) -> Result<bool> {
        let mut pending = std::mem::take(&mut self.mentions_stack);
        let mut seen = std::mem::take(&mut self.mentions_seen);
        pending.clear();
        seen.clear();
        pending.push(root);
        let mut found = false;
        let mut err = None;
        let mut steps = 0u32;
        while let Some(id) = pending.pop() {
            steps += 1;
            // Few nodes cost less to visit again than to remember.
            if steps > 64 && !seen.insert(id) {
                continue;
            }
            if let Err(e) = self.tick(0) {
                err = Some(e);
                break;
            }
            match &self.arena.get(id) {
                Node::Const(n, _) if n == name => {
                    found = true;
                    break;
                }
                Node::Pi(a, b) | Node::Lam(a, b) | Node::App(a, b) => pending.extend([*a, *b]),
                Node::Proj(n, _, expr) => {
                    if n == name {
                        found = true;
                        break;
                    }
                    pending.push(*expr);
                }
                Node::Let(a, b, c) => pending.extend([*a, *b, *c]),
                _ => (),
            }
        }
        if pending.capacity() > super::RESET_CAPACITY {
            pending = Vec::new();
        } else {
            pending.clear();
        }
        if seen.capacity() > super::RESET_CAPACITY {
            seen = crate::hash::HashSet::default();
        } else {
            seen.clear();
        }
        self.mentions_stack = pending;
        self.mentions_seen = seen;
        if let Some(e) = err {
            Err(e)
        } else {
            Ok(found)
        }
    }

    fn inductive_indices(
        &mut self,
        ty: ExprId,
        target: ExprId,
        params: usize,
        fields: usize,
        indices: usize,
    ) -> Result<Option<Vec<ExprId>>> {
        let (head, mut args) = self.spine(ty, 0)?;
        if !self.arena.expr_eq(head, target) || args.len() != params + indices {
            return Ok(None);
        }
        args.reverse();
        let expected_vars = self.variables(params + fields, 0, params);
        if !args[..params]
            .iter()
            .zip(expected_vars.iter())
            .all(|(&a, &b)| self.arena.expr_eq(a, b))
        {
            return Ok(None);
        }
        Ok(Some(args.split_off(params)))
    }

    fn recursion_view(
        &mut self,
        field: &RecursiveField,
        added: usize,
        local_fields: usize,
    ) -> Result<(Vec<ExprId>, Vec<ExprId>, ExprId)> {
        let extra = local_fields - field.index;
        let mut domains = Vec::new();
        for (i, &domain) in field.domains.iter().enumerate() {
            let domain = self.lift_from(domain, added, field.index + i, 0)?;
            domains.push(self.lift_from(domain, extra, i, 0)?);
        }
        let binders = domains.len();
        let mut indices = Vec::new();
        for &index in &field.indices {
            let index = self.lift_from(index, added, field.index + binders, 0)?;
            indices.push(self.lift_from(index, extra, binders, 0)?);
        }
        let field = self.intern(Node::Bvar(extra + binders - 1));
        let args = self.variables(binders, 0, binders);
        let value = self.apply(field, args);
        Ok((domains, indices, value))
    }

    /// Fast syntactic check of constructor result indices without allocating
    /// a `target` node or `expected_vars` in the arena (used on the deferred
    /// main-thread loading path).
    fn syntactic_inductive_indices(
        &self,
        ty: ExprId,
        ind_name: Name,
        ind_params: &[Name],
        params: usize,
        fields: usize,
        indices: usize,
    ) -> Option<Vec<ExprId>> {
        let mut head = ty;
        let mut args = Vec::with_capacity(params + indices);
        while let Node::App(f, a) = self.arena.get(head) {
            args.push(a);
            head = f;
        }
        if args.len() != params + indices {
            return None;
        }
        let Node::Const(hn, us) = self.arena.get(head) else {
            return None;
        };
        if hn != ind_name || us.len() != ind_params.len() {
            return None;
        }
        for (&u, &p) in us.iter().zip(ind_params.iter()) {
            if u != Univ::param(p) {
                return None;
            }
        }
        args.reverse();
        let depth = params + fields;
        for (slot, &arg) in args[..params].iter().enumerate() {
            if self.arena.get(arg) != Node::Bvar(depth - slot - 1) {
                return None;
            }
        }
        Some(args.split_off(params))
    }

    /// Try to register a `SimpleInductive` immediately on the loading thread
    /// and defer its full verification to a worker task. Returns `Ok(None)`
    /// when deferred, or `Ok(Some(decl))` if the inductive needs synchronous
    /// handling (zero clone on the fast path).
    fn try_defer_simple_inductive(
        &mut self,
        decl: SimpleInductive,
    ) -> Result<Option<SimpleInductive>> {
        self.refuel();
        let p = decl.num_params;
        let n = decl.num_indices;
        if decl.recursors.len() != 1
            || decl.recursors[0]
                .name
                .as_str()
                .strip_prefix(decl.name.as_str())
                != Some("s3:rec")
        {
            return Ok(Some(decl));
        }
        let rec_name = decl.recursors[0].name;
        let Ok((_, sort)) = self.telescope(decl.ty, p + n) else {
            return Ok(Some(decl));
        };
        let Node::Sort(level) = self.arena.get(sort) else {
            return Ok(Some(decl));
        };
        let m = decl.constructors.len();
        let rec = &decl.recursors[0];
        let expected_rules = if decl.flags.is_some_and(|f| !f.has_large_elim) {
            0
        } else {
            m
        };
        if rec.rules.len() != expected_rules {
            return Ok(Some(decl));
        }
        if expected_rules == m {
            for ((cname, _, cfields), (rname, _, rfields)) in
                decl.constructors.iter().zip(rec.rules.iter())
            {
                if cname != rname || cfields != rfields {
                    return Ok(Some(decl));
                }
            }
        }
        if let Some(flags) = decl.flags {
            if flags.has_projections && (m != 1 || n != 0 || flags.is_impredicative) {
                return Ok(Some(decl));
            }
            if flags.has_eta && !flags.has_projections {
                return Ok(Some(decl));
            }
            if flags.is_k != rec.k {
                return Ok(Some(decl));
            }
            if flags.has_large_elim && flags.is_impredicative {
                return Ok(Some(decl));
            }
        }
        let mut any_recursive = false;
        let mut k_indices = None;
        for (ci, &(_, cty, cfields)) in decl.constructors.iter().enumerate() {
            let Ok((cdomains, cresult)) = self.telescope(cty, p + cfields) else {
                return Ok(Some(decl));
            };
            for &field in &cdomains[p..] {
                if self.mentions(field, &decl.name)? {
                    any_recursive = true;
                    break;
                }
            }
            if rec.k && ci == 0 {
                if m != 1 || cfields != 0 {
                    return Ok(Some(decl));
                }
                let Some(idx) = self.syntactic_inductive_indices(
                    cresult,
                    decl.name,
                    &decl.params,
                    p,
                    cfields,
                    n,
                ) else {
                    return Ok(Some(decl));
                };
                k_indices = Some(idx);
            }
        }
        // For a 1-ctor 0-index structure whose field mentions the inductive,
        // run synchronously so `eta` / `structure` metadata is exact.
        if let Some(flags) = decl.flags {
            if flags.has_eta && any_recursive {
                return Ok(Some(decl));
            }
        } else if m == 1 && n == 0 && any_recursive {
            return Ok(Some(decl));
        }

        // Register inductive type constant (deferred typecheck).
        self.add_declaration(decl.name, decl.params.clone(), decl.ty, None, false, false)?;
        let decl_order = self.next_order - 1;

        // Register constructors (deferred typecheck).
        for &(cname, cty, _) in &decl.constructors {
            self.add_declaration(cname, decl.params.clone(), cty, None, false, false)?;
        }

        // Register recursor constant (deferred typecheck).
        let rec_params = rec.params.clone();
        let rec_ty = rec.ty;
        let reductions = rec.rules.clone();
        self.add_declaration(rec_name, rec_params.clone(), rec_ty, None, false, false)?;

        // Register Structure / Recursor / Inductive metadata immediately so
        // subsequent declarations see the exact same environment.
        let mut structure = None;
        let mut structure_sort = None;
        let (reg_proj, reg_eta) = match decl.flags {
            Some(flags) => (flags.has_projections, flags.has_eta),
            None => (m == 1 && n == 0, m == 1 && n == 0),
        };
        if reg_proj && let [(cname, _, cfields)] = decl.constructors.as_slice() {
            Arc::make_mut(&mut self.structures).insert(
                decl.name,
                super::projection::Structure {
                    ctor: *cname,
                    num_params: p,
                    fields: *cfields,
                    eta: reg_eta,
                },
            );
            if reg_eta {
                Arc::make_mut(&mut self.ctor_structures)
                    .insert(*cname, (decl.name, p, *cfields));
                structure = Some(decl.name);
                // A structure that may be a proposition is eta-expanded as a major
                // premise only where it is not one, unless it eliminates into every
                // sort (like `And`): then its fields are proofs and have projections.
                if decl.flags.is_none() && !positive(level) && rec_params.len() <= decl.params.len() {
                    structure_sort = Some(level);
                }
            }
        }
        Arc::make_mut(&mut self.inductive_infos).insert(
            decl.name,
            InductiveInfo {
                num_params: p,
                ctors: decl
                    .constructors
                    .iter()
                    .map(|&(cname, _, cfields)| (cname, cfields))
                    .collect(),
                all: vec![decl.name],
                flags: decl.flags,
            },
        );
        let is_nat = rec_name.as_str() == super::literal::NAT_REC;
        if let Some(indices) = &k_indices
            && !indices.is_empty()
        {
            self.pinned_nodes = self.pinned_nodes.max(self.arena.checkpoint());
        }
        Arc::make_mut(&mut self.recursors).insert(
            rec_name,
            Recursor {
                rules: reductions,
                direct_rules: super::recursor::direct_rules(
                    &self.arena,
                    &rec.rules,
                    rec_name,
                    p,
                    1,
                    m,
                ),
                rule_by_ctor: Vec::new(),
                structure,
                structure_sort,
                major_sort_check: false,
                params: rec_params,
                num_params: p,
                constructor_params: p,
                num_motives: 1,
                num_minors: m,
                num_indices: n,
                is_recursive: any_recursive,
                k_indices,
            },
        );
        Arc::make_mut(&mut self.inductives).insert(decl.name);
        self.sync_fast_const(rec_name);
        self.sync_fast_const(decl.name);
        if is_nat {
            self.refresh_nat();
        }
        // Queue full verification on a worker thread (with `decl.name` visible).
        let ind_name = decl.name;
        self.tasks.push(super::Task {
            name: ind_name,
            order: decl_order + 1,
            line: self.line,
            kind: super::TaskKind::SimpleInductive(Box::new(decl)),
        });
        Ok(None)
    }

    /// Register a simple inductive whose read-only arena checks (`telescope`,
    /// `mentions`, `rec_name`) were already precomputed in parallel during loading.
    pub(crate) fn register_prechecked_simple_inductive(
        &mut self,
        decl: SimpleInductive,
        level: Univ,
        any_recursive: bool,
        k_empty: bool,
    ) -> Result<()> {
        let recorded = self.lbin_begin(|recorder, line| {
            recorder.begin_inductive(&decl, line)
        });
        let result =
            self.register_prechecked_simple_inductive_inner(decl, level, any_recursive, k_empty);
        self.lbin_finish(recorded, result.is_ok());
        result
    }

    fn register_prechecked_simple_inductive_inner(
        &mut self,
        decl: SimpleInductive,
        level: Univ,
        any_recursive: bool,
        k_empty: bool,
    ) -> Result<()> {
        let p = decl.num_params;
        let n = decl.num_indices;
        let m = decl.constructors.len();
        let rec = &decl.recursors[0];
        let rec_name = rec.name;
        let rec_params = rec.params.clone();
        let rec_ty = rec.ty;
        let reductions = rec.rules.clone();

        self.add_declaration(decl.name, decl.params.clone(), decl.ty, None, false, false)?;
        let decl_order = self.next_order - 1;
        for &(cname, cty, _) in &decl.constructors {
            self.add_declaration(cname, decl.params.clone(), cty, None, false, false)?;
        }
        self.add_declaration(rec_name, rec_params.clone(), rec_ty, None, false, false)?;

        let mut structure = None;
        let mut structure_sort = None;
        let (reg_proj, reg_eta) = match decl.flags {
            Some(flags) => (flags.has_projections, flags.has_eta),
            None => (m == 1 && n == 0, m == 1 && n == 0),
        };
        if reg_proj && let [(cname, _, cfields)] = decl.constructors.as_slice() {
            Arc::make_mut(&mut self.structures).insert(
                decl.name,
                super::projection::Structure {
                    ctor: *cname,
                    num_params: p,
                    fields: *cfields,
                    eta: reg_eta,
                },
            );
            if reg_eta {
                Arc::make_mut(&mut self.ctor_structures)
                    .insert(*cname, (decl.name, p, *cfields));
                structure = Some(decl.name);
                // A structure that may be a proposition is eta-expanded as a major
                // premise only where it is not one, unless it eliminates into every
                // sort (like `And`): then its fields are proofs and have projections.
                if decl.flags.is_none() && !positive(level) && rec_params.len() <= decl.params.len() {
                    structure_sort = Some(level);
                }
            }
        }
        Arc::make_mut(&mut self.inductive_infos).insert(
            decl.name,
            InductiveInfo {
                num_params: p,
                ctors: decl
                    .constructors
                    .iter()
                    .map(|&(cname, _, cfields)| (cname, cfields))
                    .collect(),
                all: vec![decl.name],
                flags: decl.flags,
            },
        );
        let is_nat = rec_name.as_str() == super::literal::NAT_REC;
        let k_indices = k_empty.then(Vec::new);
        Arc::make_mut(&mut self.recursors).insert(
            rec_name,
            Recursor {
                rules: reductions,
                direct_rules: super::recursor::direct_rules(
                    &self.arena,
                    &rec.rules,
                    rec_name,
                    p,
                    1,
                    m,
                ),
                rule_by_ctor: Vec::new(),
                structure,
                structure_sort,
                major_sort_check: false,
                params: rec_params,
                num_params: p,
                constructor_params: p,
                num_motives: 1,
                num_minors: m,
                num_indices: n,
                is_recursive: any_recursive,
                k_indices,
            },
        );
        Arc::make_mut(&mut self.inductives).insert(decl.name);
        self.sync_fast_const(rec_name);
        self.sync_fast_const(decl.name);
        if is_nat {
            self.refresh_nat();
        }
        let ind_name = decl.name;
        self.tasks.push(super::Task {
            name: ind_name,
            order: decl_order + 1,
            line: self.line,
            kind: super::TaskKind::SimpleInductive(Box::new(decl)),
        });
        Ok(())
    }

    fn validate_simple_inductive_flags(
        flags: InductiveFlags,
        level: Univ,
        is_prop: bool,
        num_indices: usize,
        constructors: &[Constructor],
        rec: &SimpleRecursor,
    ) -> Result<()> {
        let m = constructors.len();
        let is_rec = constructors.iter().any(|c| !c.recursive.is_empty());
        if flags.is_impredicative && !is_prop {
            return Err(Error::new(
                "inductive marked as impredicative must live in Prop".into(),
            ));
        }
        if flags.has_projections {
            if m != 1 {
                return Err(Error::new(
                    "inductive with projections must have exactly one constructor".into(),
                ));
            }
            if num_indices != 0 {
                return Err(Error::new(
                    "inductive with projections cannot have indices".into(),
                ));
            }
            if flags.is_impredicative {
                return Err(Error::new(
                    "impredicative inductive cannot have projections".into(),
                ));
            }
            if flags.has_eta && is_rec {
                return Err(Error::new("recursive inductive cannot have eta".into()));
            }
        } else if flags.has_eta {
            return Err(Error::new(
                "inductive cannot have eta without projections".into(),
            ));
        }
        if flags.is_k && (!is_prop || m != 1 || !constructors[0].fields.is_empty()) {
            return Err(Error::new("inductive cannot be marked as K-like".into()));
        }
        if rec.k != flags.is_k {
            return Err(Error::new("invalid recursor K rule".into()));
        }
        if flags.has_large_elim {
            if flags.is_impredicative {
                return Err(Error::new(
                    "impredicative inductive cannot have large elimination".into(),
                ));
            }
            if !positive(level) {
                let allowed = m == 0 || (m == 1 && (flags.has_eta || flags.is_k));
                if !allowed {
                    return Err(Error::new(
                        "large elimination from an inductive that may be in Prop".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Whether `actual` is structurally `lift_from(lift_from(src, a1, c1),
    /// a2, c2)`, mirroring `rewrite`: a bound variable `i` entered under
    /// `d` binders becomes `i` if `i < c + d` and `i + a` otherwise, for
    /// each shift in turn; every other node is unchanged. This is exactly
    /// the term the construction interns, so a `true` here implies
    /// `expr_eq` against the constructed term.
    fn lift_eq(
        &self,
        src: ExprId,
        actual: ExprId,
        a1: u32,
        c1: u32,
        a2: u32,
        c2: u32,
        stack: &mut Vec<(ExprId, ExprId, u32)>,
    ) -> bool {
        // Identity on every loose variable of `src` (the same condition
        // under which `lift_from` returns its input): compare directly.
        let identity = |id: ExprId| match self.arena.highest_bvar(id) {
            None => true,
            Some(highest) => (a1 == 0 || highest < c1 as usize) && (a2 == 0 || highest < c2 as usize),
        };
        if identity(src) {
            return self.arena.expr_eq(src, actual);
        }
        stack.clear();
        stack.push((src, actual, 0u32));
        while let Some((src, actual, depth)) = stack.pop() {
            if src == actual && identity(src) {
                continue;
            }
            match (self.arena.get(src), self.arena.get(actual)) {
                (Node::Bvar(i), Node::Bvar(j)) => {
                    let mut expected = i;
                    if expected >= (c1 + depth) as usize {
                        match expected.checked_add(a1 as usize) {
                            Some(next) => expected = next,
                            None => return false,
                        }
                    }
                    if expected >= (c2 + depth) as usize {
                        match expected.checked_add(a2 as usize) {
                            Some(next) => expected = next,
                            None => return false,
                        }
                    }
                    if expected != j {
                        return false;
                    }
                }
                (Node::App(f1, x1), Node::App(f2, x2)) => {
                    stack.push((x1, x2, depth));
                    stack.push((f1, f2, depth));
                }
                (Node::Lam(d1, b1), Node::Lam(d2, b2))
                | (Node::Pi(d1, b1), Node::Pi(d2, b2)) => {
                    stack.push((b1, b2, depth + 1));
                    stack.push((d1, d2, depth));
                }
                (Node::Let(t1, v1, b1), Node::Let(t2, v2, b2)) => {
                    stack.push((b1, b2, depth + 1));
                    stack.push((v1, v2, depth));
                    stack.push((t1, t2, depth));
                }
                (Node::Proj(n1, i1, e1), Node::Proj(n2, i2, e2)) => {
                    if n1 != n2 || i1 != i2 {
                        return false;
                    }
                    stack.push((e1, e2, depth));
                }
                // Leaves `rewrite` leaves alone, compared as `expr_eq` does.
                (Node::Local(i), Node::Local(j)) => {
                    if i != j {
                        return false;
                    }
                }
                (Node::Sort(u), Node::Sort(v)) => {
                    if u != v {
                        return false;
                    }
                }
                (Node::Const(n, us), Node::Const(m, vs)) => {
                    if n != m || us != vs {
                        return false;
                    }
                }
                (Node::Nat(n1), Node::Nat(n2)) => {
                    if n1 != n2 {
                        return false;
                    }
                }
                (Node::String(s1), Node::String(s2)) => {
                    if s1 != s2 {
                        return false;
                    }
                }
                (Node::ByteArray(b1), Node::ByteArray(b2)) => {
                    if b1 != b2 && b1.as_bytes() != b2.as_bytes() {
                        return false;
                    }
                }
                (Node::ErasedProof, Node::ErasedProof) => {}
                _ => return false,
            }
        }
        true
    }

    fn vterm_eq(
        &self,
        nodes: &[VTerm],
        root: u32,
        actual: ExprId,
        stack: &mut Vec<(u32, ExprId)>,
        lift_stack: &mut Vec<(ExprId, ExprId, u32)>,
    ) -> bool {
        stack.clear();
        stack.push((root, actual));
        while let Some((v, actual)) = stack.pop() {
            match nodes[v as usize] {
                VTerm::Exact(id) => {
                    if !self.arena.expr_eq(id, actual) {
                        return false;
                    }
                }
                VTerm::Lift(src, a1, c1, a2, c2) => {
                    if !self.lift_eq(src, actual, a1, c1, a2, c2, lift_stack) {
                        return false;
                    }
                }
                VTerm::Bvar(i) => {
                    if self.arena.get(actual) != Node::Bvar(i as usize) {
                        return false;
                    }
                }
                VTerm::Sort(u) => {
                    if self.arena.get(actual) != Node::Sort(u) {
                        return false;
                    }
                }
                VTerm::App(f, x) => {
                    let Node::App(f2, x2) = self.arena.get(actual) else {
                        return false;
                    };
                    stack.push((x, x2));
                    stack.push((f, f2));
                }
                VTerm::Pi(d, b) => {
                    let Node::Pi(d2, b2) = self.arena.get(actual) else {
                        return false;
                    };
                    stack.push((b, b2));
                    stack.push((d, d2));
                }
                VTerm::Lam(d, b) => {
                    let Node::Lam(d2, b2) = self.arena.get(actual) else {
                        return false;
                    };
                    stack.push((b, b2));
                    stack.push((d, d2));
                }
            }
        }
        true
    }

    /// Only-accept shift-aware comparison of the declared recursor type
    /// and rules against the plain form `check_simple_recursor_construct`
    /// builds, without interning the lifted terms. Returns `true` only
    /// when the declared terms are structurally exactly that plain form;
    /// any mismatch, overflow, or doubt returns `false` and the caller
    /// falls back to construction, which alone may reject. The virtual
    /// term below mirrors the construction step for step, including the
    /// double shift of `recursion_view`.
    #[allow(clippy::too_many_arguments)]
    fn recursor_cmp(
        &mut self,
        p: usize,
        n: usize,
        parameters: &[ExprId],
        indices: &[ExprId],
        constructors: &[Constructor],
        target: ExprId,
        motive_level: Univ,
        expected_rules: usize,
        rec: &SimpleRecursor,
    ) -> bool {
        let m = constructors.len();
        if rec.rules.len() != expected_rules
            || p > 1_000_000
            || n > 1_000_000
            || m > 1_000_000
            || constructors.iter().any(|c| c.fields.len() > 1_000_000)
        {
            return false;
        }
        for (ctor, &(name, _, fields)) in constructors.iter().zip(rec.rules.iter()) {
            if name != ctor.name || fields != ctor.fields.len() {
                return false;
            }
        }
        let mut nodes: Vec<VTerm> = Vec::with_capacity(512);
        let mut prefix: Vec<u32> = Vec::with_capacity(p + 1 + m);
        for &parameter in parameters {
            let Ok(erased) = self.erase_parameter_annotation(parameter) else {
                return false;
            };
            prefix.push(v_push(&mut nodes, VTerm::Exact(erased)));
        }
        let target_v = v_push(&mut nodes, VTerm::Exact(target));
        let major = v_apply_vars(&mut nodes, target_v, p + n,
            0,
            p + n,
            0,
        );
        let sort = v_push(&mut nodes, VTerm::Sort(motive_level));
        let motive = v_push(&mut nodes, VTerm::Pi(major, sort));
        let index_domains: Vec<u32> = indices
            .iter()
            .map(|&idx| v_push(&mut nodes, VTerm::Exact(idx)))
            .collect();
        prefix.push(v_bind(&mut nodes, &index_domains, motive, false));
        for ctor in constructors {
            let added = prefix.len() - p;
            let f = ctor.fields.len();
            let r = ctor.recursive.len();
            let local = p + added + f + r;
            let mut fields: Vec<u32> = Vec::with_capacity(f + r);
            for (i, &domain) in ctor.fields.iter().enumerate() {
                fields.push(v_push(
                    &mut nodes,
                    VTerm::Lift(domain, added as u32, i as u32, 0, 0),
                ));
            }
            let ctor_v = v_push(&mut nodes, VTerm::Exact(ctor.term));
            let mut value = v_apply_vars(&mut nodes, ctor_v, local,
                0,
                p,
                0,
            );
            value = v_apply_vars(&mut nodes, value, local, p + added, f, 0);
            let fun = v_push(&mut nodes, VTerm::Bvar((local - p - 1) as u32));
            let mut result_args: Vec<u32> = ctor
                .indices
                .iter()
                .map(|&idx| {
                    v_push(
                        &mut nodes,
                        VTerm::Lift(idx, added as u32, f as u32, r as u32, 0),
                    )
                })
                .collect();
            result_args.push(value);
            let result = v_apply(&mut nodes, fun, &result_args);
            for (j, field) in ctor.recursive.iter().enumerate() {
                let local = p + added + f + j;
                let extra = f + j - field.index;
                let binders = field.domains.len();
                let domains: Vec<u32> = field
                    .domains
                    .iter()
                    .enumerate()
                    .map(|(t, &domain)| {
                        v_push(
                            &mut nodes,
                            VTerm::Lift(
                                domain,
                                added as u32,
                                (field.index + t) as u32,
                                extra as u32,
                                t as u32,
                            ),
                        )
                    })
                    .collect();
                let mut hyp_args: Vec<u32> = field
                    .indices
                    .iter()
                    .map(|&idx| {
                        v_push(
                            &mut nodes,
                            VTerm::Lift(
                                idx,
                                added as u32,
                                (field.index + binders) as u32,
                                extra as u32,
                                binders as u32,
                            ),
                        )
                    })
                    .collect();
                let field_v = v_push(&mut nodes, VTerm::Bvar((extra + binders - 1) as u32));
                let field_value = v_apply_vars(&mut nodes, field_v, binders,
                    0,
                    binders,
                    0,
                );
                hyp_args.push(field_value);
                let fun = v_push(
                    &mut nodes,
                    VTerm::Bvar((local + binders - p - 1) as u32),
                );
                let hypothesis = v_apply(&mut nodes, fun, &hyp_args);
                fields.push(v_bind(&mut nodes, &domains, hypothesis, false));
            }
            let minor = v_bind(&mut nodes, &fields, result, false);
            prefix.push(minor);
        }
        let added = m + 1;
        let mut tail: Vec<u32> = indices
            .iter()
            .enumerate()
            .map(|(i, &idx)| v_push(&mut nodes, VTerm::Lift(idx, added as u32, i as u32, 0, 0)))
            .collect();
        let depth = prefix.len() + n;
        let target_v = v_push(&mut nodes, VTerm::Exact(target));
        let mut major = v_apply_vars(&mut nodes, target_v, depth,
            0,
            p,
            0,
        );
        major = v_apply_vars(&mut nodes, major, depth, prefix.len(), n, 0);
        tail.push(major);
        let fun = v_push(&mut nodes, VTerm::Bvar((depth - p) as u32));
        let result = v_apply_vars(&mut nodes, fun, depth + 1, prefix.len(), n + 1, 0);
        let result = v_bind(&mut nodes, &tail, result, false);
        let ty = v_bind(&mut nodes, &prefix, result, false);
        let mut stack: Vec<(u32, ExprId)> = Vec::with_capacity(64);
        let mut lift_stack: Vec<(ExprId, ExprId, u32)> = Vec::with_capacity(64);
        if !self.vterm_eq(&nodes, ty, rec.ty, &mut stack, &mut lift_stack) {
            return false;
        }
        let rec_levels: Vec<_> = rec.params.iter().copied().map(Univ::param).collect();
        let rec_term = self.intern(Node::Const(rec.name, Levels::from_univs(&rec_levels)));
        for (i, (ctor, &(_, rhs, fields))) in
            constructors.iter().zip(rec.rules.iter()).enumerate()
        {
            let depth = prefix.len() + fields;
            let minor_v = v_push(&mut nodes, VTerm::Bvar((m + fields - i - 1) as u32));
            let mut body = v_apply_vars(&mut nodes, minor_v, depth,
                prefix.len(),
                fields,
                0,
            );
            for field in &ctor.recursive {
                let extra = fields - field.index;
                let binders = field.domains.len();
                let domains: Vec<u32> = field
                    .domains
                    .iter()
                    .enumerate()
                    .map(|(t, &domain)| {
                        v_push(
                            &mut nodes,
                            VTerm::Lift(
                                domain,
                                added as u32,
                                (field.index + t) as u32,
                                extra as u32,
                                t as u32,
                            ),
                        )
                    })
                    .collect();
                let mut hyp_args: Vec<u32> = field
                    .indices
                    .iter()
                    .map(|&idx| {
                        v_push(
                            &mut nodes,
                            VTerm::Lift(
                                idx,
                                added as u32,
                                (field.index + binders) as u32,
                                extra as u32,
                                binders as u32,
                            ),
                        )
                    })
                    .collect();
                let field_v = v_push(&mut nodes, VTerm::Bvar((extra + binders - 1) as u32));
                let field_value = v_apply_vars(&mut nodes, field_v, binders,
                    0,
                    binders,
                    0,
                );
                hyp_args.push(field_value);
                // `lift(call, binders, 0)`: the constant head is unchanged
                // and every argument variable shifts by `binders`.
                let rec_v = v_push(&mut nodes, VTerm::Exact(rec_term));
                let call = v_apply_vars(&mut nodes, rec_v, depth,
                    0,
                    prefix.len(),
                    binders,
                );
                let hypothesis = v_apply(&mut nodes, call, &hyp_args);
                let hypothesis = v_bind(&mut nodes, &domains, hypothesis, true);
                body = v_push(&mut nodes, VTerm::App(body, hypothesis));
            }
            let rule_fields: Vec<u32> = ctor
                .fields
                .iter()
                .enumerate()
                .map(|(i, &field)| {
                    v_push(
                        &mut nodes,
                        VTerm::Lift(field, added as u32, i as u32, 0, 0),
                    )
                })
                .collect();
            let body = v_bind(&mut nodes, &rule_fields, body, true);
            let expected = v_bind(&mut nodes, &prefix, body, true);
            if !self.vterm_eq(&nodes, expected, rhs, &mut stack, &mut lift_stack) {
                return false;
            }
        }
        true
    }

    /// Check the declared recursor type and rules: the shift-aware
    /// comparator accepts when it proves exact equality with the plain
    /// form; otherwise construction + `expr_eq` decides (and alone may
    /// reject). `AITP_CHECK_RECURSOR_CMP=1` always constructs too and
    /// asserts comparator-accept implies construction-accept.
    #[allow(clippy::too_many_arguments)]
    fn check_simple_recursor(
        &mut self,
        p: usize,
        n: usize,
        parameters: &[ExprId],
        indices: &[ExprId],
        constructors: &[Constructor],
        target: ExprId,
        motive_level: Univ,
        expected_rules: usize,
        rec: &SimpleRecursor,
    ) -> Result<()> {
        let cmp = self.recursor_cmp(
            p,
            n,
            parameters,
            indices,
            constructors,
            target,
            motive_level,
            expected_rules,
            rec,
        );
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CHECK.get_or_init(|| std::env::var_os("AITP_CHECK_RECURSOR_CMP").is_some()) {
            let constructed = self.check_simple_recursor_construct(
                p,
                n,
                parameters,
                indices,
                constructors,
                target,
                motive_level,
                expected_rules,
                rec,
            );
            eprintln!("reccmp cmp={cmp} construct={}", constructed.is_ok());
            assert!(
                !cmp || constructed.is_ok(),
                "recursor comparator accepted what construction rejects"
            );
            return constructed;
        }
        if cmp {
            return Ok(());
        }
        self.check_simple_recursor_construct(
            p,
            n,
            parameters,
            indices,
            constructors,
            target,
            motive_level,
            expected_rules,
            rec,
        )
    }

    /// The original plain-form construction + `expr_eq` comparison.
    #[allow(clippy::too_many_arguments)]
    fn check_simple_recursor_construct(
        &mut self,
        p: usize,
        n: usize,
        parameters: &[ExprId],
        indices: &[ExprId],
        constructors: &[Constructor],
        target: ExprId,
        motive_level: Univ,
        expected_rules: usize,
        rec: &SimpleRecursor,
    ) -> Result<()> {
        let m = constructors.len();
        let sort = self.intern(Node::Sort(motive_level));
        let target_args = self.variables(p + n, 0, p + n);
        let major = self.apply(target, target_args);
        let motive = self.intern(Node::Pi(major, sort));
        let motive = self.bind(indices, motive, false);
        let mut prefix = Vec::with_capacity(p + 1 + m);
        for &parameter in parameters {
            prefix.push(self.erase_parameter_annotation(parameter)?);
        }
        prefix.push(motive);
        for ctor in constructors {
            let added = prefix.len() - p;
            let f = ctor.fields.len();
            let r = ctor.recursive.len();
            let local = p + added + f + r;
            let mut fields = Vec::with_capacity(f + r);
            for (i, &domain) in ctor.fields.iter().enumerate() {
                fields.push(self.lift_from(domain, added, i, 0)?);
            }
            let mut ctor_args = self.variables(local, 0, p);
            ctor_args.extend(self.variables(local, p + added, f));
            let value = self.apply(ctor.term, ctor_args);
            let fun = self.intern(Node::Bvar(local - p - 1));
            let mut result_indices = Vec::with_capacity(ctor.indices.len());
            for &idx in &ctor.indices {
                let idx = self.lift_from(idx, added, f, 0)?;
                result_indices.push(self.lift(idx, r, 0)?);
            }
            let result = self.apply(fun, result_indices.into_iter().chain([value]));
            for (j, field) in ctor.recursive.iter().enumerate() {
                let local = p + added + f + j;
                let (domains, indices, value) = self.recursion_view(field, added, f + j)?;
                let fun = self.intern(Node::Bvar(local + domains.len() - p - 1));
                let hypothesis = self.apply(fun, indices.into_iter().chain([value]));
                fields.push(self.bind(&domains, hypothesis, false));
            }
            let minor = self.bind(&fields, result, false);
            prefix.push(minor);
        }
        let added = m + 1;
        let mut tail = Vec::with_capacity(n + 1);
        for (i, &idx) in indices.iter().enumerate() {
            tail.push(self.lift_from(idx, added, i, 0)?);
        }
        let depth = prefix.len() + n;
        let mut args = self.variables(depth, 0, p);
        args.extend(self.variables(depth, prefix.len(), n));
        tail.push(self.apply(target, args));
        let fun = self.intern(Node::Bvar(depth - p));
        let args = self.variables(depth + 1, prefix.len(), n + 1);
        let result = self.apply(fun, args);
        let result = self.bind(&tail, result, false);
        let ty = self.bind(&prefix, result, false);
        if !self.arena.expr_eq(ty, rec.ty) || rec.rules.len() != expected_rules {
            return Err(Error::new(
                "invalid inductive recursor type or rule count".into(),
            ));
        }
        let rec_levels: Vec<_> = rec.params.iter().copied().map(Univ::param).collect();
        let rec_term = self.intern(Node::Const(
            rec.name,
            Levels::from_univs(&rec_levels),
        ));
        for (i, (ctor, &(name, rhs, fields))) in constructors.iter().zip(rec.rules.iter()).enumerate() {
            if name != ctor.name || fields != ctor.fields.len() {
                return Err(Error::new("invalid recursor constructor or field count".into()));
            }
            let depth = prefix.len() + fields;
            let minor = self.intern(Node::Bvar(m + fields - i - 1));
            let args = self.variables(depth, prefix.len(), fields);
            let mut body = self.apply(minor, args);
            let call_args = self.variables(depth, 0, prefix.len());
            let call = self.apply(rec_term, call_args);
            for field in &ctor.recursive {
                let (domains, indices, value) = self.recursion_view(field, added, fields)?;
                let call = self.lift(call, domains.len(), 0)?;
                let hypothesis = self.apply(call, indices.into_iter().chain([value]));
                let hypothesis = self.bind(&domains, hypothesis, true);
                body = self.intern(Node::App(body, hypothesis));
            }
            let mut rule_fields = Vec::with_capacity(fields);
            for (i, &field) in ctor.fields.iter().enumerate() {
                rule_fields.push(self.lift_from(field, added, i, 0)?);
            }
            let body = self.bind(&rule_fields, body, true);
            let expected = self.bind(&prefix, body, true);
            if !self.arena.expr_eq(rhs, expected) {
                return Err(Error::new("invalid inductive recursor rule".into()));
            }
        }
        Ok(())
    }


    /// Verify a deferred `SimpleInductive` declaration completely on a worker
    /// thread (constants and metadata were already registered during loading).
    pub(super) fn verify_simple_inductive(&mut self, decl: &SimpleInductive) -> Result<()> {
        let _frame = crate::diag::enter(crate::diag::Phase::Inductive, decl.ty.raw(), 0);
        self.params.set(&decl.params);
        self.refuel();
        self.clear_working_state();
        self.eval_fuel = self.fuel;

        let p = decl.num_params;
        let n = decl.num_indices;
        let (domains, sort) = self.type_telescope(decl.ty, p, n)?;
        let Node::Sort(level) = self.arena.get(sort) else {
            return Err(Error::new("invalid inductive result sort".into()));
        };
        let (parameters, indices) = domains.split_at(p);
        let universes = decl
            .params
            .iter()
            .copied()
            .map(Univ::param)
            .collect::<Vec<_>>();
        let target = self.intern(Node::Const(
            decl.name,
            Levels::from_univs(&universes),
        ));
        let is_prop = self.level_eq(level, Univ::ZERO)?;
        let mut singleton_elimination = decl.constructors.len() <= 1;
        let mut constructors = Vec::with_capacity(decl.constructors.len());
        for &(name, ty, fields) in &decl.constructors {
            let (domains, result) = self.telescope(ty, p + fields)?;
            let mut context = Vec::with_capacity(p);
            for (&actual, &expected) in domains[..p].iter().zip(parameters) {
                if !self.arena.expr_eq(actual, expected)
                    && !self.defeq(actual, expected, &mut context, 0, false)?
                {
                    return Err(Error::new(
                        "invalid inductive constructor parameter telescope".into(),
                    ));
                }
                context.push(expected);
            }
            let result_indices = self
                .inductive_indices(result, target, p, fields, n)?
                .ok_or_else(|| Error::new("invalid inductive constructor result".into()))?;
            for &idx in &result_indices {
                if self.mentions(idx, &decl.name)? {
                    return Err(Error::new(
                        "unsupported: recursive constructor result index".into(),
                    ));
                }
            }
            let hc_sorts = self.hc_field_sorts(&decl.params, parameters, &domains[p..]);
            let mut recursive = Vec::new();
            let mut ctx = if hc_sorts.is_none() {
                parameters.to_vec()
            } else {
                Vec::new()
            };
            for (i, &field) in domains[p..].iter().enumerate() {
                if self.mentions(field, &decl.name)? {
                    let mut reduced = self.whnf(field, 0)?;
                    let mut binders = Vec::new();
                    while let Node::Pi(domain, body) = self.arena.get(reduced) {
                        binders.push(domain);
                        reduced = self.whnf(body, 0)?;
                    }
                    if let Some(args) =
                        self.inductive_indices(reduced, target, p, i + binders.len(), n)?
                    {
                        // As in Lean's `check_positivity`, a recursive occurrence in the
                        // domain of a field's (reduced) telescope is negative.
                        for &domain in &binders {
                            if self.mentions(domain, &decl.name)? {
                                return Err(Error::kinded(
                                    ErrKind::NonPositive,
                                    "negative recursive occurrence in constructor field",
                                ));
                            }
                        }
                        for &arg in &args {
                            if self.mentions(arg, &decl.name)? {
                                return Err(Error::new(
                                    "invalid nested occurrence in a recursive field index".into(),
                                ));
                            }
                        }
                        recursive.push(RecursiveField {
                            index: i,
                            domains: binders,
                            indices: args,
                        });
                    } else if self.mentions(reduced, &decl.name)? {
                        let (head, _) = self.spine(reduced, 0)?;
                        if let Node::Const(name, _) = &self.arena.get(head) {
                            if *name == decl.name {
                                return Err(Error::new(
                                    "non-uniform parameters in a recursive occurrence".into(),
                                ));
                            }
                            if self.recursors.contains_key(name) {
                                return Err(Error::new(
                                    "recursive occurrence under a recursor in a constructor field"
                                        .into(),
                                ));
                            }
                        }
                        return Err(Error::new(
                            "invalid nested occurrence in a constructor field".into(),
                        ));
                    } else {
                        for &domain in &binders {
                            if self.mentions(domain, &decl.name)? {
                                return Err(Error::kinded(
                                    ErrKind::NonPositive,
                                    "negative recursive occurrence in constructor field",
                                ));
                            }
                        }
                    }
                }
                let field_sort = match &hc_sorts {
                    Some(sorts) => sorts[i],
                    None => {
                        let sort = self.sort_of(field, &mut ctx, 0)?;
                        ctx.push(field);
                        sort
                    }
                };
                let allow_higher_field = match decl.flags {
                    Some(flags) => flags.is_impredicative,
                    None => is_prop,
                };
                if !allow_higher_field && !self.level_eq(Univ::max(level, field_sort), level)? {
                    return Err(Error::new("invalid inductive constructor field universe".into()));
                }
                let field_var = Node::Bvar(fields - i - 1);
                singleton_elimination &= result_indices
                    .iter()
                    .any(|&idx| self.arena.get(idx) == field_var)
                    || self.level_eq(field_sort, Univ::ZERO)?;
            }
            let term = self.intern(Node::Const(name, Levels::from_univs(&universes)));
            constructors.push(Constructor {
                name,
                term,
                fields: domains[p..]
                    .iter()
                    .map(|&d| self.erase_parameter_annotation(d))
                    .collect::<Result<_>>()?,
                indices: result_indices,
                recursive,
            });
        }

        let rec = &decl.recursors[0];
        let m = constructors.len();
        let (motive_level, expected_rules) = if let Some(flags) = decl.flags {
            Self::validate_simple_inductive_flags(flags, level, is_prop, n, &constructors, rec)?;
            let motive_level = if !flags.has_large_elim {
                if rec.params != decl.params {
                    return Err(Error::new("invalid recursor universe parameters".into()));
                }
                Univ::ZERO
            } else if rec.params.get(1..) == Some(decl.params.as_slice())
                && !decl.params.contains(&rec.params[0])
            {
                Univ::param(rec.params[0])
            } else {
                return Err(Error::new("invalid recursor universe parameters".into()));
            };
            (motive_level, if flags.has_large_elim { m } else { 0 })
        } else {
            let motive_level = if rec.params == decl.params {
                Univ::ZERO
            } else if rec.params.get(1..) == Some(decl.params.as_slice())
                && !decl.params.contains(&rec.params[0])
            {
                if !positive(level) && !singleton_elimination {
                    return Err(Error::new(
                        "large elimination from an inductive that may be in Prop".into(),
                    ));
                }
                Univ::param(rec.params[0])
            } else {
                return Err(Error::new("invalid recursor universe parameters".into()));
            };
            let expected_k = is_prop && m == 1 && constructors[0].fields.is_empty();
            if rec.k != expected_k {
                return Err(Error::new("invalid recursor K rule".into()));
            }
            (motive_level, m)
        };
        self.check_simple_recursor(
            p,
            n,
            parameters,
            indices,
            &constructors,
            target,
            motive_level,
            expected_rules,
            rec,
        )?;
        Ok(())
    }

    pub(crate) fn add_simple_inductive(&mut self, decl: SimpleInductive) -> Result<()> {
        let recorded = self.lbin_begin(|recorder, line| {
            recorder.begin_inductive(&decl, line)
        });
        let result = self.add_simple_inductive_recorded(decl);
        self.lbin_finish(recorded, result.is_ok());
        result
    }

    fn add_simple_inductive_recorded(&mut self, mut decl: SimpleInductive) -> Result<()> {
        let _frame = crate::diag::enter(crate::diag::Phase::Inductive, decl.ty.raw(), 0);
        let unsafe_names = decl.is_unsafe.then(|| {
            let mut names = vec![decl.name];
            names.extend(decl.constructors.iter().map(|(n, _, _)| *n));
            names.extend(decl.recursors.iter().map(|r| r.name));
            names
        });
        // Unsafe inductives are verified on the loading thread so that their
        // names can be marked unsafe before other declarations are checked.
        if self.defer && !decl.is_unsafe {
            match self.try_defer_simple_inductive(decl)? {
                None => return Ok(()),
                Some(fallback) => decl = fallback,
            }
        }
        let temp_idx = self.arena.begin_temp_index();
        #[cfg(feature = "attribution")]
        let span = crate::attribution::begin(self.line, decl.name.as_str(), "inductive", "inductive", self);
        let res = self.add_simple_inductive_inline(decl);
        #[cfg(feature = "attribution")]
        if let Some(span) = span {
            span.finish(if res.is_ok() { "ok" } else { "error" }, self.checkpoint(), || self.profile_tables());
        }
        self.arena.end_temp_index(temp_idx);
        if res.is_ok() && let Some(names) = unsafe_names {
            self.mark_unsafe_names(names);
        }
        res
    }

    fn add_simple_inductive_inline(&mut self, decl: SimpleInductive) -> Result<()> {
        let p = decl.num_params;
        let n = decl.num_indices;
        let rec_name = Name::from(format!("{}s3:rec", decl.name.as_str()));
        if decl.recursors.len() != 1 || decl.recursors[0].name != rec_name {
            return Err(Error::new("invalid inductive recursor name or count".into()));
        }
        self.add_lowered(decl.name, decl.params.clone(), decl.ty, None, false, false)?;
        let (domains, sort) = self.type_telescope(decl.ty, p, n)?;
        let Node::Sort(level) = self.arena.get(sort) else {
            return Err(Error::new("invalid inductive result sort".into()));
        };
        let (parameters, indices) = domains.split_at(p);
        let universes = decl
            .params
            .iter()
            .copied()
            .map(Univ::param)
            .collect::<Vec<_>>();
        let target = self.intern(Node::Const(
            decl.name,
            Levels::from_univs(&universes),
        ));
        let is_prop = self.level_eq(level, Univ::ZERO)?;
        let mut singleton_elimination = decl.constructors.len() <= 1;
        let mut constructors = Vec::new();
        for (name, ty, fields) in decl.constructors {
            let mut proof_fields = Vec::with_capacity(fields);
            let (domains, result) = self.telescope(ty, p + fields)?;
            let mut context = Vec::new();
            for (&actual, &expected) in domains[..p].iter().zip(parameters) {
                if !self.arena.expr_eq(actual, expected)
                    && !self.defeq(actual, expected, &mut context, 0, false)?
                {
                    return Err(Error::new(
                        "invalid inductive constructor parameter telescope".into(),
                    ));
                }
                context.push(expected);
            }
            let result_indices = self
                .inductive_indices(result, target, p, fields, n)?
                .ok_or_else(|| Error::new("invalid inductive constructor result".into()))?;
            for &idx in &result_indices {
                if self.mentions(idx, &decl.name)? {
                    return Err(Error::new(
                        "unsupported: recursive constructor result index".into(),
                    ));
                }
            }
            let hc_sorts = self.hc_field_sorts(&decl.params, parameters, &domains[p..]);
            let mut recursive = Vec::new();
            let mut ctx = if hc_sorts.is_none() {
                parameters.to_vec()
            } else {
                Vec::new()
            };
            for (i, &field) in domains[p..].iter().enumerate() {
                if self.mentions(field, &decl.name)? {
                    let mut reduced = self.whnf(field, 0)?;
                    let mut binders = Vec::new();
                    while let Node::Pi(domain, body) = self.arena.get(reduced) {
                        binders.push(domain);
                        reduced = self.whnf(body, 0)?;
                    }
                    if let Some(args) =
                        self.inductive_indices(reduced, target, p, i + binders.len(), n)?
                    {
                        // As in Lean's `check_positivity`, a recursive occurrence in the
                        // domain of a field's (reduced) telescope is negative.
                        for &domain in &binders {
                            if self.mentions(domain, &decl.name)? {
                                return Err(Error::kinded(
                                    ErrKind::NonPositive,
                                    "negative recursive occurrence in constructor field",
                                ));
                            }
                        }
                        for &arg in &args {
                            if self.mentions(arg, &decl.name)? {
                                return Err(Error::new(
                                    "invalid nested occurrence in a recursive field index".into(),
                                ));
                            }
                        }
                        recursive.push(RecursiveField {
                            index: i,
                            domains: binders,
                            indices: args,
                        });
                    } else if self.mentions(reduced, &decl.name)? {
                        let (head, _) = self.spine(reduced, 0)?;
                        if let Node::Const(name, _) = &self.arena.get(head) {
                            if *name == decl.name {
                                return Err(Error::new(
                                    "non-uniform parameters in a recursive occurrence".into(),
                                ));
                            }
                            if self.recursors.contains_key(name) {
                                return Err(Error::new(
                                    "recursive occurrence under a recursor in a constructor field"
                                        .into(),
                                ));
                            }
                        }
                        return Err(Error::new(
                            "invalid nested occurrence in a constructor field".into(),
                        ));
                    } else {
                        for &domain in &binders {
                            if self.mentions(domain, &decl.name)? {
                                return Err(Error::kinded(
                                    ErrKind::NonPositive,
                                    "negative recursive occurrence in constructor field",
                                ));
                            }
                        }
                    }
                }
                let field_sort = match &hc_sorts {
                    Some(sorts) => sorts[i],
                    None => {
                        let sort = self.sort_of(field, &mut ctx, 0)?;
                        ctx.push(field);
                        sort
                    }
                };
                let allow_higher_field = match decl.flags {
                    Some(flags) => flags.is_impredicative,
                    None => is_prop,
                };
                if !allow_higher_field && !self.level_eq(Univ::max(level, field_sort), level)? {
                    return Err(Error::new("invalid inductive constructor field universe".into()));
                }
                proof_fields.push(self.level_eq(field_sort, Univ::ZERO)?);
                let field_var = Node::Bvar(fields - i - 1);
                singleton_elimination &= result_indices
                    .iter()
                    .any(|&idx| self.arena.get(idx) == field_var)
                    || self.level_eq(field_sort, Univ::ZERO)?;
            }
            self.add_lowered(name, decl.params.clone(), ty, None, false, false)?;
            Arc::make_mut(&mut self.proof_fields).insert(name, proof_fields);
            let term = self.intern(Node::Const(
                name,
                Levels::from_univs(&universes),
            ));
            constructors.push(Constructor {
                name,
                term,
                fields: domains[p..]
                    .iter()
                    .map(|&d| self.erase_parameter_annotation(d))
                    .collect::<Result<_>>()?,
                indices: result_indices,
                recursive,
            });
        }

        let rec = decl.recursors.into_iter().next().unwrap();
        let m = constructors.len();
        let (motive_level, expected_rules) = if let Some(flags) = decl.flags {
            Self::validate_simple_inductive_flags(flags, level, is_prop, n, &constructors, &rec)?;
            let motive_level = if !flags.has_large_elim {
                if rec.params != decl.params {
                    return Err(Error::new("invalid recursor universe parameters".into()));
                }
                Univ::ZERO
            } else if rec.params.get(1..) == Some(decl.params.as_slice())
                && !decl.params.contains(&rec.params[0])
            {
                Univ::param(rec.params[0])
            } else {
                return Err(Error::new("invalid recursor universe parameters".into()));
            };
            (motive_level, if flags.has_large_elim { m } else { 0 })
        } else {
            let motive_level = if rec.params == decl.params {
                Univ::ZERO
            } else if rec.params.get(1..) == Some(decl.params.as_slice())
                && !decl.params.contains(&rec.params[0])
            {
                if !positive(level) && !singleton_elimination {
                    return Err(Error::new(
                        "large elimination from an inductive that may be in Prop".into(),
                    ));
                }
                Univ::param(rec.params[0])
            } else {
                return Err(Error::new("invalid recursor universe parameters".into()));
            };
            let expected_k = is_prop && m == 1 && constructors[0].fields.is_empty();
            if rec.k != expected_k {
                return Err(Error::new("invalid recursor K rule".into()));
            }
            (motive_level, m)
        };
        self.check_simple_recursor(
            p,
            n,
            parameters,
            indices,
            &constructors,
            target,
            motive_level,
            expected_rules,
            &rec,
        )?;
        let reductions = rec.rules.clone();
        self.add_lowered(rec.name, rec.params.clone(), rec.ty, None, false, false)?;
        let mut structure = None;
        let mut structure_sort = None;
        if let Some(flags) = decl.flags {
            if flags.has_projections && let [ctor] = constructors.as_slice() {
                Arc::make_mut(&mut self.structures).insert(
                    decl.name,
                    super::projection::Structure {
                        ctor: ctor.name,
                        num_params: p,
                        fields: ctor.fields.len(),
                        eta: flags.has_eta,
                    },
                );
                if flags.has_eta {
                    Arc::make_mut(&mut self.ctor_structures)
                        .insert(ctor.name, (decl.name, p, ctor.fields.len()));
                    structure = Some(decl.name);
                }
            }
        } else {
            if let [ctor] = constructors.as_slice()
                && n == 0
            {
                let eta = ctor.recursive.is_empty();
                Arc::make_mut(&mut self.structures).insert(
                    decl.name,
                    super::projection::Structure {
                        ctor: ctor.name,
                        num_params: p,
                        fields: ctor.fields.len(),
                        eta,
                    },
                );
                if eta {
                    Arc::make_mut(&mut self.ctor_structures)
                        .insert(ctor.name, (decl.name, p, ctor.fields.len()));
                }
            }
            if let [ctor] = constructors.as_slice()
                && n == 0
                && ctor.recursive.is_empty()
            {
                structure = Some(decl.name);
                // A structure that may be a proposition is eta-expanded as a major
                // premise only where it is not one, unless it eliminates into every
                // sort (like `And`): then its fields are proofs and have projections.
                if !positive(level) && rec.params.len() <= decl.params.len() {
                    structure_sort = Some(level);
                }
            }
        }
        Arc::make_mut(&mut self.inductive_infos).insert(
            decl.name,
            InductiveInfo {
                num_params: p,
                ctors: constructors
                    .iter()
                    .map(|c| (c.name, c.fields.len()))
                    .collect(),
                all: vec![decl.name],
                flags: decl.flags,
            },
        );
        let is_nat = rec.name.as_str() == super::literal::NAT_REC;
        let rec_name = rec.name;
        let k_indices = rec.k.then(|| constructors[0].indices.clone());
        if let Some(indices) = &k_indices
            && !indices.is_empty()
        {
            self.pinned_nodes = self.pinned_nodes.max(self.arena.checkpoint());
        }
        Arc::make_mut(&mut self.recursors).insert(
            rec_name,
            Recursor {
                rules: reductions,
                direct_rules: super::recursor::direct_rules(
                    &self.arena,
                    &rec.rules,
                    rec_name,
                    p,
                    1,
                    m,
                ),
                rule_by_ctor: Vec::new(),
                structure,
                structure_sort,
                major_sort_check: false,
                params: rec.params,
                num_params: p,
                constructor_params: p,
                num_motives: 1,
                num_minors: m,
                num_indices: n,
                is_recursive: constructors.iter().any(|c| !c.recursive.is_empty()),
                k_indices,
            },
        );
        Arc::make_mut(&mut self.inductives).insert(decl.name);
        self.sync_fast_const(rec_name);
        self.sync_fast_const(decl.name);
        if is_nat {
            self.refresh_nat();
        }
        Ok(())
    }
}
