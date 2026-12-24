//! Immediate dominators by semi-NCA: Lengauer-Tarjan semidominators over a depth-first numbering, then
//! nearest common ancestors. Vertex 0 stands for whatever leads into the graph from outside.

use super::NONE;

/// The graph a [`Solver`] walks.
pub trait Links {
    /// Where the targets of `node` are, for [`Links::target`]. A target of `NONE` ends them early.
    fn span(&self, node: u32) -> (usize, usize);
    fn target(&self, at: usize) -> u32;
    /// Give `node` its number, when it is part of the graph and has none.
    fn claim(&mut self, node: u32, number: u32) -> bool;
    /// The number of `node`, when it is part of the graph; `order` has the nodes by number.
    fn number(&self, node: u32, order: &[u32]) -> Option<u32>;
    /// Something outside the graph leads to `node`.
    fn entered(&self, node: u32) -> bool;
}

/// Dominators of one graph after another; the arrays are kept between them, unless one was big.
#[derive(Default)]
pub struct Solver {
    /// Nodes by number, from 1.
    pub order: Vec<u32>,
    /// Immediate dominators, as numbers; the parents in the depth-first forest until those are known.
    pub dom: Vec<u32>,
    semi: Vec<u32>,
    /// The lowest semidominator on the way up to `ancestor`, which paths are compressed to. Then room for the
    /// jumps and the depths.
    label: Vec<u32>,
    ancestor: Vec<u32>,
    has_depths: bool,
    /// The edges by numbers: where the targets of each vertex end, and them.
    ends: Vec<u32>,
    targets: Vec<u32>,
    /// Where each vertex's predecessors with higher numbers start, then the predecessors.
    starts: Vec<u32>,
    predecessors: Vec<u32>,
    /// Open vertices: the next target and the end.
    stack: Vec<(u32, usize, usize)>,
    path: Vec<u32>,
}

/// Vertices a solver keeps the room for.
const MOST_KEPT: usize = 1 << 16;

impl Solver {
    /// Number what the `roots` reach and find every dominator.
    pub fn solve(&mut self, links: &mut impl Links, roots: impl Iterator<Item = u32>) {
        if self.order.len() > MOST_KEPT {
            *self = Solver::default();
        }
        self.order.clear();
        self.dom.clear();
        self.has_depths = false;
        self.order.push(NONE);
        self.dom.push(0);
        for root in roots {
            self.walk(links, root);
        }
        if self.order.len() <= 2 {
            self.dom.fill(0);
            self.targets.clear();
            self.ends.clear();
            return;
        }
        self.number_edges(links);
        self.collect(links);
        self.semidominators();
        // The nearest common ancestor of parent and semidominator among the dominators so far, which are
        // final for every smaller number.
        for vertex in 1..self.order.len() {
            let mut candidate = self.dom[vertex];
            while candidate > self.semi[vertex] {
                candidate = self.dom[candidate as usize];
            }
            self.dom[vertex] = candidate;
        }
        if self.order.len() > MOST_KEPT {
            (self.semi, self.starts, self.predecessors) = (Vec::new(), Vec::new(), Vec::new());
        }
    }

    /// Vertices numbered, the outside not counted.
    pub fn len(&self) -> usize {
        self.order.len() - 1
    }

    /// Number everything `root` reaches that has no number, depth first.
    fn walk(&mut self, links: &mut impl Links, root: u32) {
        if !links.claim(root, self.order.len() as u32) {
            return;
        }
        let (start, end) = links.span(root);
        self.stack.push((self.order.len() as u32, start, end));
        self.order.push(root);
        self.dom.push(0);
        while let Some(frame) = self.stack.last_mut() {
            let (number, next, end) = *frame;
            let node = if next == end { NONE } else { links.target(next) };
            if node == NONE {
                self.stack.pop();
                continue;
            }
            // A vertex on its last target is done with: drop it before going down, so a long chain needs no
            // more room than a short one.
            if next + 1 == end {
                self.stack.pop();
            } else {
                frame.1 += 1;
            }
            if links.claim(node, self.order.len() as u32) {
                let (start, end) = links.span(node);
                self.stack.push((self.order.len() as u32, start, end));
                self.order.push(node);
                self.dom.push(number);
            }
        }
    }

    /// Look up the numbers of all targets once: each takes two looks into big tables.
    fn number_edges(&mut self, links: &impl Links) {
        let Solver { order, ends, targets, .. } = self;
        ends.clear();
        ends.push(0);
        targets.clear();
        for &node in &order[1..] {
            let (start, end) = links.span(node);
            let all = (start..end).map(|at| links.target(at)).take_while(|&target| target != NONE);
            targets.extend(all.filter_map(|target| links.number(target, order)));
            ends.push(u32::try_from(targets.len()).expect("fewer edges than fit four bytes"));
        }
    }

    /// The lowest semidominator each vertex has from predecessors with lower numbers, which are its
    /// ancestors, and lists of the predecessors with higher ones.
    fn collect(&mut self, links: &impl Links) {
        let count = self.order.len();
        self.semi.clear();
        self.semi.extend_from_slice(&self.dom);
        for vertex in 1..count {
            if links.entered(self.order[vertex]) {
                self.semi[vertex] = 0;
            }
        }
        self.starts.clear();
        self.starts.resize(count + 1, 0);
        each_edge(&self.ends, &self.targets, |from, to| {
            if from < to {
                self.semi[to] = self.semi[to].min(from as u32);
            } else if from > to && self.semi[to] != 0 {
                self.starts[to] += 1;
            }
        });
        let mut total = 0;
        for start in &mut self.starts {
            total += *start;
            *start = total;
        }
        self.predecessors.clear();
        self.predecessors.resize(total as usize, 0);
        // Filled from the end of each list, so its start is left in `starts`.
        each_edge(&self.ends, &self.targets, |from, to| {
            if from > to && self.semi[to] != 0 {
                self.starts[to] -= 1;
                self.predecessors[self.starts[to] as usize] = from as u32;
            }
        });
    }

    fn semidominators(&mut self) {
        let count = self.order.len();
        self.label.clear();
        self.label.extend_from_slice(&self.semi);
        self.ancestor.clear();
        self.ancestor.extend_from_slice(&self.dom);
        for vertex in (1..count).rev() {
            if self.semi[vertex] == 0 {
                self.label[vertex] = 0;
                continue;
            }
            let mut semi = self.semi[vertex];
            for at in self.starts[vertex] as usize..self.starts[vertex + 1] as usize {
                semi = semi.min(self.eval(self.predecessors[at], vertex as u32));
            }
            self.semi[vertex] = semi;
            self.label[vertex] = semi;
        }
    }

    /// The lowest semidominator from `vertex` up to, not including, the first ancestor numbered `linked` or
    /// lower, compressing the path.
    fn eval(&mut self, vertex: u32, linked: u32) -> u32 {
        if self.ancestor[vertex as usize] <= linked {
            return self.label[vertex as usize];
        }
        let mut top = vertex;
        while self.ancestor[top as usize] > linked {
            self.path.push(top);
            top = self.ancestor[top as usize];
        }
        let (above, mut lowest) = (self.ancestor[top as usize], self.label[top as usize]);
        while let Some(on_path) = self.path.pop() {
            lowest = lowest.min(self.label[on_path as usize]);
            self.label[on_path as usize] = lowest;
            self.ancestor[on_path as usize] = above;
        }
        lowest
    }

    /// Call `found(dominator, sibling, target)` for every edge that reaches `target` from outside its
    /// dominator: from `sibling`, another vertex `dominator` dominates, or from below it. All are numbers.
    /// Only for dominators whose node `wanted` accepts.
    pub fn siblings(&mut self, wanted: impl Fn(u32) -> bool, mut found: impl FnMut(u32, u32, u32)) {
        let (ends, targets) = (std::mem::take(&mut self.ends), std::mem::take(&mut self.targets));
        each_edge(&ends, &targets, |from, to| {
            let dominator = self.dom[to];
            if dominator == 0
                || dominator == from as u32
                || from == to
                || !wanted(self.order[dominator as usize])
            {
                return;
            }
            let sibling = self.child_above(from as u32, dominator);
            if sibling != to as u32 {
                found(dominator, sibling, to as u32);
            }
        });
        (self.ends, self.targets) = (ends, targets);
    }

    /// The vertex right below `dominator` on the way up from `vertex`, which `dominator` dominates.
    fn child_above(&mut self, mut vertex: u32, dominator: u32) -> u32 {
        for _ in 0..PLAIN_STEPS {
            let above = self.dom[vertex as usize];
            if above == dominator {
                return vertex;
            }
            vertex = above;
        }
        if !self.has_depths {
            self.index_depths();
        }
        let (depths, jumps) = (&self.ancestor, &self.label);
        let depth = depths[dominator as usize] + 1;
        while depths[vertex as usize] > depth {
            let jump = jumps[vertex as usize];
            vertex = if depths[jump as usize] >= depth { jump } else { self.dom[vertex as usize] };
        }
        vertex
    }

    /// Depths in the dominator tree, and for each vertex an ancestor to jump to, spaced so that any other
    /// is a logarithmic number of steps away.
    fn index_depths(&mut self) {
        self.has_depths = true;
        let (depths, jumps) = (&mut self.ancestor, &mut self.label);
        depths.clear();
        jumps.clear();
        depths.push(0);
        jumps.push(0);
        for &above in &self.dom[1..] {
            depths.push(depths[above as usize] + 1);
            let jump = jump_from(above, |at| depths[at as usize], |at| jumps[at as usize]);
            jumps.push(jump);
        }
    }
}

/// Steps up a tree one at a time before its jumps are worth building.
pub const PLAIN_STEPS: usize = 32;

/// Where a child of `above` jumps to: twice as far as `above` does when its last two jumps were equal, else
/// to `above`.
pub fn jump_from(above: u32, depth: impl Fn(u32) -> u32, jump: impl Fn(u32) -> u32) -> u32 {
    let once = jump(above);
    let twice = jump(once);
    let (near, middle, far) = (depth(above), depth(once), depth(twice));
    if near - middle == middle - far && near != middle { twice } else { above }
}

/// Visit every edge between numbered vertices, sources in order.
fn each_edge(ends: &[u32], targets: &[u32], mut visit: impl FnMut(usize, usize)) {
    for (from, ends) in (1..).zip(ends.windows(2)) {
        for &to in &targets[ends[0] as usize..ends[1] as usize] {
            visit(from, to as usize);
        }
    }
}
