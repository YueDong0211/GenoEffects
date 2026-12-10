"""Classify pairs of gene-tree leaves under rooted duplication/loss reconciliation."""
from __future__ import annotations

import csv
from io import StringIO
import math
from pathlib import Path


def _read_pairs_or_mapping(path, fields, optional_id=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        expected = [set(fields)]
        if optional_id:
            expected.append(set(fields) | {optional_id})
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or set(header) not in expected:
            suffix = f', optionally {optional_id}' if optional_id else ''
            raise ValueError(f"{Path(path).name} requires {' and '.join(fields)}{suffix}.")
        rows = []
        for row in reader:
            if None in row or any(not row.get(k) or not row[k].strip() for k in header):
                raise ValueError(f'Incomplete or extra field in {Path(path).name} at line {reader.line_num}.')
            rows.append(tuple(row[k].strip() for k in fields))
        if not rows:
            raise ValueError(f'{Path(path).name} contains no records.')
        return rows


def _newick(text, source):
    try:
        from Bio import Phylo
        from Bio.Phylo.NewickIO import NewickError, tokenizer
    except ImportError as error:
        raise ImportError('Pairwise orthology support requires Biopython (Bio.Phylo).') from error
    if not text.strip().endswith(';'):
        raise ValueError(f'{source} requires a semicolon-terminated Newick tree.')
    try:
        tree = Phylo.read(StringIO(text), 'newick')
    except (NewickError, ValueError, TypeError, IndexError, RuntimeError) as error:
        raise ValueError(f'{source}: {error}') from error
    # Biopython retains only the last comment per node. Inspect the original tokens
    # so a later note cannot mask an unrooted flag; quoted labels remain labels.
    if any(t.startswith('[') and t[1:-1].strip().upper() == '&U'
           for t in (match.group(0) for match in tokenizer.finditer(text))):
        raise ValueError(f'{source} was explicitly declared unrooted. Supply a rooted tree.')
    return tree.root


class _RootedTree:
    """Topology index. Contract unary vertices and explicitly zero-length internal edges."""
    def __init__(self, root, source):
        self.children = []
        self.parent = []
        self.depth = []
        self.leaves = {}
        self.zero_edges = 0
        self.unary_nodes = 0
        stack = [(root, -1, True)]
        while stack:
            node, parent, preceding_edges_zero = stack.pop()
            if node.branch_length is not None and (not math.isfinite(node.branch_length) or node.branch_length < 0):
                raise ValueError(f'{source} contains a negative or nonfinite branch length.')
            unary = len(node.clades) == 1
            all_zero = preceding_edges_zero and node.branch_length == 0
            zero = bool(node.clades) and parent != -1 and all_zero
            if unary or zero:
                self.zero_edges += int(zero)
                self.unary_nodes += int(unary)
                stack.extend((child, parent, all_zero if parent != -1 else True) for child in reversed(node.clades))
                continue
            i = len(self.children)
            self.children.append([])
            self.parent.append(parent)
            self.depth.append(0 if parent == -1 else self.depth[parent] + 1)
            if parent != -1:
                self.children[parent].append(i)
            if node.clades:
                stack.extend((child, i, True) for child in reversed(node.clades))
            else:
                label = node.name
                if not label or label in self.leaves:
                    raise ValueError(f'{source} has an unnamed or duplicated terminal ID {label!r}.')
                self.leaves[label] = i
        if not self.leaves:
            raise ValueError(f'{source} has no named leaves.')

    def lca(self, a, b):
        while self.depth[a] > self.depth[b]:
            a = self.parent[a]
        while self.depth[b] > self.depth[a]:
            b = self.parent[b]
        while a != b:
            a, b = self.parent[a], self.parent[b]
        return a


def _reconcile(gene, species, mapping):
    """Map every gene clade to the species-tree LCA of its represented species."""
    nodes = [None] * len(gene.children)
    for label, node in gene.leaves.items():
        if label not in mapping:
            raise ValueError(f'Gene-tree terminal {label!r} has no leaf-to-species mapping.')
        nodes[node] = species.leaves[mapping[label]]
    for i in range(len(nodes) - 1, -1, -1):
        children = gene.children[i]
        if children:
            s = nodes[children[0]]
            for child in children[1:]:
                s = species.lca(s, nodes[child])
            nodes[i] = s
    return nodes


def evaluate(tree_path, species_tree_path, leaves_path, pairs_path):
    """Count equal-weight rooted gene-tree draws for explicitly supplied gene pairs."""
    sp_text = Path(species_tree_path).read_text(encoding='utf-8-sig')
    species = _RootedTree(_newick(sp_text, 'Species tree'), 'Species tree')
    leaf_rows = _read_pairs_or_mapping(leaves_path, ('leaf_id', 'species_id'), optional_id='protein_id')
    mapping = dict(leaf_rows)
    if len(mapping) != len(leaf_rows):
        raise ValueError('Each gene leaf must have exactly one mapping row.')
    absent_species = set(mapping.values()) - set(species.leaves)
    if absent_species:
        raise ValueError(f'Species absent from fixed species tree: {sorted(absent_species)[0]!r}.')
    pairs = _read_pairs_or_mapping(pairs_path, ('leaf_a', 'leaf_b'))
    used = set()
    counts = []
    for a, b in pairs:
        if a == b or a not in mapping or b not in mapping:
            raise ValueError(f'Each pair requires two distinct mapped gene leaves: {(a,b)!r}.')
        pair = frozenset((a, b))
        if pair in used:
            raise ValueError(f'Duplicate unordered pair: {(a,b)!r}.')
        used.add(pair)
        counts.append(dict(speciation_draws=0, duplication_draws=0, unresolved_draws=0, missing_draws=0))
    total = zero = unary = 0
    with Path(tree_path).open(encoding='utf-8-sig') as handle:
        for line, text in enumerate(handle, 1):
            if not text.strip():
                continue
            source = f'Gene-tree draw, line {line}'
            gene = _RootedTree(_newick(text, source), source)
            nodes = _reconcile(gene, species, mapping)
            total += 1
            zero += gene.zero_edges
            unary += gene.unary_nodes
            for (a, b), counter in zip(pairs, counts):
                if a not in gene.leaves or b not in gene.leaves:
                    counter['missing_draws'] += 1
                    continue
                ancestor = gene.lca(gene.leaves[a], gene.leaves[b])
                children = gene.children[ancestor]
                mapped = nodes[ancestor]
                if len(children) != 2 or len(species.children[mapped]) > 2:
                    counter['unresolved_draws'] += 1
                elif any(nodes[c] == mapped for c in children):
                    counter['duplication_draws'] += 1
                else:
                    counter['speciation_draws'] += 1
    if total == 0:
        raise ValueError('Supply at least one rooted posterior gene-tree draw.')
    rows = []
    for (a, b), counter in zip(pairs, counts):
        s, d = counter['speciation_draws'], counter['duplication_draws']
        resolved = s + d
        rows.append(dict(leaf_a=a, leaf_b=b, species_a=mapping[a], species_b=mapping[b], draws_total=total,
                         resolved_draws=resolved, **counter, orthology_support_conditional=s/resolved if resolved else None,
                         orthology_lower_all_draws=s/total, orthology_upper_all_draws=(total-d)/total))
    return dict(schema='oryvia.orthology_tree_support.v1', rows=rows,
                diagnostics=dict(draws_total=total, species=len(species.leaves), mapped_leaves=len(mapping),
                                 pairs=len(rows), sequence_information_assessed=False, species_zero_internal_edges_contracted=species.zero_edges,
                                 gene_zero_internal_edges_contracted=zero, species_unary_nodes_contracted=species.unary_nodes,
                                 gene_unary_nodes_contracted=unary),
                interpretation='For each pair, map its gene-tree MRCA and each child to species-tree LCAs. A resolved duplication contributes zero and a resolved speciation one. Conditional support divides speciation counts by resolved draws. All-draw bounds assign missing or unresolved draws zero or one. No hard decision threshold is applied. Bounds describe the supplied draws and are not sampling intervals. Fixed rooting and topology priors can imply support even in uninformative sequences; the tree-only input cannot measure evidence gained from sequence data.',
                assumptions='The input root is the declared biological root. One stream represents the same gene family, with equal-weight post-burn-in posterior draws on a fixed rooted species tree. A missing leaf contributes no event call. Zero-length internal edges are contracted; local polytomies remain unresolved. Results are conditional on the duplication/loss model, leaf identity and species topology. ILS, transfer and gene conversion can mimic duplication. Correlated draws are not independent replicates.',
                reference_urls=['https://doi.org/10.1093/bioinformatics/17.9.821'])

