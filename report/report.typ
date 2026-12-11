// Math 168 final project report (PNAS-style two-column layout).
// Compile from the repo root:  typst compile report/report.typ
// Figures are produced by final/visualize.py, final/classify.py and final/results_figure.py.

#let pnas-blue = rgb("#1f4e79")
#let sans = ("Liberation Sans", "Noto Sans")

#set document(
  title: "Where a paper sits, not what it looks like: identifying research fields from citation-network structure",
  author: ("Tyler Do", "Andrew Suh", "Allan Zhang"),
)
#set page(
  paper: "us-letter",
  margin: (x: 0.6in, top: 0.7in, bottom: 0.75in),
  columns: 2,
  numbering: "1",
  footer: context [
    #set text(7pt, fill: luma(90))
    Do, Suh, Zhang #h(1fr) Math 168 final project report #h(1fr) #counter(page).display()
  ],
)
#set columns(gutter: 0.25in)
#set text(font: sans, size: 8.8pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.8em, first-line-indent: (amount: 1em, all: false))
#show math.equation: set text(font: "New Computer Modern Math", size: 9.2pt)
#set math.equation(numbering: "(1)")

#set heading(numbering: none)
#show heading.where(level: 1): it => block(above: 1.2em, below: 0.6em, text(9.5pt, weight: "bold", fill: pnas-blue, it.body))
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.4em, text(8.8pt, weight: "bold", it.body))

#show figure.caption: it => {
  set text(7.6pt)
  set par(justify: true, leading: 0.45em)
  align(left)[#text(weight: "bold")[#it.supplement #context it.counter.display(it.numbering).] #it.body]
}
#set figure(gap: 0.6em)
#show figure: set block(spacing: 1.1em)
#set figure.caption(separator: none)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
#show table: set text(7.6pt)

#let rule = line(length: 100%, stroke: 0.5pt + luma(160))

// ---------------------------------------------------------------- title block
#place(top, float: true, scope: "parent", clearance: 1.4em)[
  #set par(justify: false, first-line-indent: 0pt)
  #text(7.5pt, fill: pnas-blue, weight: "bold")[MATH 168 · INTRODUCTION TO NETWORKS · FINAL PROJECT REPORT]
  #v(0.3em)
  #text(17pt, weight: "bold")[Where a paper sits, not what it looks like: identifying research fields from citation-network structure]
  #v(0.5em)
  #text(10pt)[Tyler Do, Andrew Suh, and Allan Zhang]
  #v(0.2em)
  #text(7.5pt, fill: luma(80))[December 2026. Code: #link("https://github.com/giyushino/math168-final")[github.com/giyushino/math168-final]]
  #v(0.8em)
  #grid(
    columns: (1fr, 2fr),
    gutter: 0.25in,
    block(fill: rgb("#eef3f8"), inset: 8pt, radius: 2pt, width: 100%)[
      #set par(justify: true)
      #text(8pt, weight: "bold", fill: pnas-blue)[Significance]
      #v(0.2em)
      #text(7.8pt)[
        Disciplines differ visibly in how they produce and cite research: mathematicians write in pairs, biomedical teams in groups of six. We ask whether such differences are strong enough that a paper's field can be read off the citation network alone. On 6,000 papers from six fields, individual structural properties of a paper identify its field about three times better than chance, but a paper's *position* in the network (which papers it is connected to) is far more informative than its *shape*. Communities found by modularity maximization, with no field labels at all, predict field better than all 15 structural features together. The predictive power of citation networks for discipline is overwhelmingly a story of homophily.
      ]
    ],
    [
      #set par(justify: true)
      #text(weight: "bold")[
        We test whether a scientific paper's field can be identified from its network properties, using the tools of Math 168. Using OpenAlex, we sample 1,000 articles (2015–2019) from each of six fields, add the works they cite, and build a citation graph of 64,727 papers and 264,001 citations. Citations are strongly assortative by field: the field partition has modularity $Q = 0.72$, which is 89% of its maximum possible value. We compute 15 per-paper features (degree, clustering, $k$-core, PageRank, hubs and authorities, betweenness, team size) that never use any neighbor's field label, and compare classifiers against a baseline that predicts the most common field among a paper's neighbors. With features alone, gradient boosting reaches macro-F1 $0.50$ (chance $0.15$) and a GraphSAGE network, which also aggregates the features of neighbors, reaches $0.58$. The neighbor-label vote alone reaches $0.73$, and GraphSAGE with neighbor labels $0.78$. Ablations show that local structure (clustering, $k$-core) adds little; the most informative single feature, the hub score, works because it encodes proximity to the dense physics cluster. We confirm this with community detection: the community of a paper, found by modularity maximization without labels, explains 89% of the variance of its hub score, and replaces all position features with a gain in macro-F1 from $0.50$ to $0.68$. Field is therefore largely identifiable from where a paper sits in the network, not from what its neighborhood looks like.
      ]
    ],
  )
  #v(0.3em)
  #rule
]

// ---------------------------------------------------------------- body
= Introduction

Scientific fields differ in how research is produced. Large teams dominate experimental biomedicine, while mathematics remains a discipline of one or two authors. Newman's analysis of collaboration networks @newman2001collab found exactly such field-dependent differences in team size and clustering. Citation practices also differ: reference lists vary in length, and some fields cite mostly within themselves while others draw on many neighbors.

This raises a natural network-science question: *are these differences strong enough that a paper's field can be identified from its network properties alone?* If so, *which properties matter?* We study both questions on the citation network, where nodes are papers and a directed edge $i -> j$ means paper $i$ cites paper $j$. We pose them as concrete, testable goals:

+ *Q1.* Given only structural features of a paper (degree, clustering, centralities, team size), how accurately can its field be predicted?
+ *Q2.* Which features carry the signal, and are they genuinely _local_ properties of a paper, or proxies for its _position_ in the network?
+ *Q3.* How much additional accuracy comes from knowing the fields of a paper's neighbors, i.e. from homophily @mcpherson2001homophily?

Q3 matters for interpreting Q1. _Homophily_, or assortative mixing, is the tendency of nodes to connect to nodes of their own type (Lecture 11, Def. 1.3); here, of papers to cite papers of their own field. Citation networks are highly homophilous, so any method that propagates information along edges, including graph neural networks, can succeed simply by "asking the neighbors". We therefore separate methods that use neighbors' labels from those that do not, and compare every method on the same cross-validation folds.

*Connection to the course.* Every network measure in this report is one defined in the Math 168 lecture notes @hoare2026notes, and we follow their notation; "Lecture $n$" below refers to these notes, whose associated reading is Newman's textbook @newman2018networks. We use centrality (Lectures 6–8), groups of nodes ($k$-cores, Lecture 8), clustering coefficients and structural equivalence (Lecture 9), homophily and modularity (Lecture 11), properties of real-world networks and degree distributions (Lectures 11–12), the stochastic block model (Lectures 19 and 21), and community detection by modularity maximization (Lectures 20–21). The new context is supervised classification: we use these measures as inputs to machine-learning models, and use the course's theory to explain what the models learn.

= Data

== OpenAlex
OpenAlex @priem2022openalex is an open index of over 250 million scholarly works. Each work has a list of referenced works, an author list with institutional affiliations, a citation count, and a _primary topic_ in a four-level hierarchy: domain, field (26 in total), subfield, and topic. We use the field of the primary topic as the class label.

== Sampling design
A uniformly random sample of papers is almost useless as a network: in an exploratory download of 5,000 random 2025 articles per field, 95–100% of papers had no citation to any other sampled paper. We therefore use a _seed-and-expand_ design (`final/ingest.py`):

+ *Seeds.* For six fields (Computer Science, Physics & Astronomy, Medicine, Mathematics, Social Sciences, and Biochemistry, Genetics & Molecular Biology) we draw 1,000 random journal articles published 2015–2019 with at least five references. Older papers have had time to accumulate citations.
+ *Expansion.* We add the works cited by the seeds (one hop), choosing for each field the most-cited references up to an equal per-field budget (59,709 works in total).
+ *Edges.* We keep every citation whose two endpoints are both in this node set.

The result (@tab:fields) is a directed graph of $n = 64,727$ papers and $264,001$ citations. It has the properties of real-world networks described in Lecture 11, §2. First, 95.5% of the papers lie in one giant weakly connected component. As in the patent-citation network of Lecture 11 (Examples 2.1–2.2), there is no large strongly connected component, because citations point backwards in time and the graph is almost a directed acyclic graph. Second, it shows the small-world effect: the mean shortest-path distance in the giant component, ignoring direction and estimated by breadth-first search from 200 random papers, is $ell = 7.3$, below $ln n = 11.0$, and the largest distance found is 20. Of the cited works, 84.5% belong to one of the six seed fields. We also build the co-authorship graph of the same papers (175,774 authors, 795,453 edges, excluding papers with more than 50 authors as in @newman2001collab).

All classification is evaluated on the 6,000 *seeds*: they are a random sample of their fields, whereas cited works are selected for being cited and have very different degree profiles.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([*Field*], [*Papers*], [*Auth.*], [*Within*], [$⟨k⟩$], [$⟨C⟩$]),
    table.hline(stroke: 0.4pt),
    [Computer Science], [9,173], [3.0], [86%], [8.2], [0.34],
    [Physics], [9,558], [5.8], [91%], [12.3], [0.42],
    [Medicine], [11,015], [6.1], [78%], [4.8], [0.40],
    [Mathematics], [8,999], [2.2], [85%], [7.4], [0.43],
    [Social Sciences], [8,261], [2.2], [74%], [4.0], [0.27],
    [Biochem./Genetics], [8,605], [6.2], [79%], [7.7], [0.35],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Per-field summary of the citation graph. _Papers_: seeds and cited works of that field. _Auth._: mean authors per seed paper. _Within_: share of the field's outgoing citations that stay in the field. $⟨k⟩$ and $⟨C⟩$: mean degree and average clustering coefficient $C_"WS" = 1/n sum_i C_i$ (Lecture 9, §1) of the undirected subgraph induced by the field's papers.],
) <tab:fields>

= Mathematical framework

We use the convention of the lecture notes (Lecture 6, Comment 1.9): the adjacency matrix $A in {0,1}^(n times n)$ has $A_(i j) = 1$ if there is an edge $j -> i$, that is, if paper $j$ cites paper $i$. The in-degree $k_i^"in" = sum_j A_(i j)$ is then the number of citations paper $i$ receives, and the out-degree $k_i^"out" = sum_j A_(j i)$ the number of references it makes, both counted within the sample. Measures that ignore direction use the symmetric matrix $W$ with $W_(i j) = max(A_(i j), A_(j i))$, degrees $k_i = sum_j W_(i j)$, and $m = 1/2 sum_i k_i = 263,172$ undirected edges.

== Node features
For each paper we compute 15 features, grouped for ablation (`final/features.py`). Heavy-tailed counts are transformed by $log(1 + x)$.

*Global* (from OpenAlex, independent of our sample): total citations received; citations per year since publication; length of the reference list.

*Sample degree* (degree centrality, Lecture 6, §1.1): $k_i^"in"$ and $k_i^"out"$; the share of a paper's references that are in the sample; the mean degree of its neighbors.

*Local structure:* the local clustering coefficient (Lecture 9, §1) @watts1998small, the fraction of pairs of neighbors of $i$ that are themselves connected,
$ C_i = (2 T_i) / (k_i (k_i - 1)), $
where $T_i$ is the number of connected pairs of neighbors of $i$ in $W$, i.e. the number of triangles through $i$, and $1/2 k_i (k_i - 1)$ the number of pairs; and the core number, the largest $k$ such that $i$ belongs to a $k$-core, a maximal set of nodes each joined to at least $k$ of the others (Lecture 8, Def. 2.5) @seidman1983kcore.

*Position.* Eigenvector centrality is the natural first choice, but it is unusable here: in a directed network it is positive only for nodes in a strongly connected component with at least two nodes (Lecture 6, Example 1.10 and Comment 1.11), and a citation graph has almost none. We therefore use the two remedies from Lecture 7. _PageRank_ (Lecture 7, §1.1) @page1999pagerank gives every paper a baseline centrality $beta$ and divides the centrality a paper passes on by its number of references:
$ bold(x) = alpha A D^(-1) bold(x) + beta bold(1), quad D_(j j) = max(1, k_j^"out"), $
with $alpha = 0.85$. _Hubs and authorities_ (Lecture 7, §1.2) @kleinberg1999hits assign each paper an authority score $x_i$ (it is cited by good hubs) and a hub score $y_i$ (it cites good authorities):
$ bold(x) = alpha A bold(y), quad bold(y) = beta A^T bold(x), $
so that $bold(x)$ is the leading eigenvector of $A A^T$ and $bold(y)$ the leading eigenvector of $A^T A$, i.e. the leading left and right singular vectors of $A$. By the Perron–Frobenius theorem (Lecture 6, Theorem 1.4) these have non-negative entries. Finally, _betweenness centrality_ (Lecture 8, Def. 1.1) is
$ x_i = sum_s sum_t n_(s t)^i / g_(s t), $
where $g_(s t)$ is the number of shortest paths from $s$ to $t$ in $W$ and $n_(s t)^i$ the number of those that pass through $i$. We estimate it from 500 random sources $s$ @brandes2001betweenness @brandes2007pivots.

*Team:* number of authors and of distinct institutions. These are not properties of the citation graph, but they are the degree of the paper in the bipartite paper–author network whose projection is the co-authorship graph @newman2001collab.

No feature uses the field label of any other paper.

== Degree distributions
Following Lecture 12, let $p_k$ be the fraction of nodes with degree $k$ and $P(k) = sum_(ell >= k) p_ell$ the cumulative distribution (Def. 2.3). A power law $p_k = C k^(-alpha)$ for $k >= k_min$ appears as a straight line of slope $-(alpha - 1)$ in a log-log plot of $P(k)$. We estimate $alpha$ with the approximate maximum-likelihood estimator of Lecture 12, §2 @clauset2009powerlaw,
$ hat(alpha) = 1 + N [sum_(i : k_i >= k_min) ln (k_i / (k_min - 1\/2))]^(-1), $ <eq:mle>
where $N$ is the number of nodes with $k_i >= k_min$, with standard error $(hat(alpha) - 1) \/ sqrt(N)$.

== Homophily and modularity
We measure homophily by the modularity of Lecture 11 (Def. 1.6). If $g_i$ is the group (here, the field) of node $i$,
$ Q = 1 / (2 m) sum_(i, j) (W_(i j) - (k_i k_j) / (2 m)) delta_(g_i g_j), $ <eq:modularity>
the fraction of edges that join nodes of the same group minus the fraction expected in the configuration model, in which the expected number of edges between $i$ and $j$ is $k_i k_j \/ 2m$ (Lecture 11, §1.1; Lecture 16). $Q > 0$ indicates assortative mixing. Writing $e_(c c)$ for the fraction of edges inside group $c$ and $a_c$ for the fraction of edge ends attached to group $c$, @eq:modularity is $Q = sum_c (e_(c c) - a_c^2)$. Its largest possible value for these group sizes is $Q_max = 1 - sum_c a_c^2 < 1$, reached when every edge stays within a group. The ratio $Q \/ Q_max in [-1, 1]$ is Newman's assortativity coefficient @newman2003mixing, which makes networks with different group sizes comparable.

== Community detection
Homophily is measured with known groups; community detection asks for groups given only the network (Lecture 20). Following Lecture 20, §1.1, we look for the labels $g_i$ that maximize @eq:modularity. For two groups, with $s_i = plus.minus 1$ and the modularity matrix $B_(i j) = W_(i j) - k_i k_j \/ 2m$,
$ Q = 1 / (4 m) bold(s)^T B bold(s). $
Maximizing this exactly is NP-hard (Lecture 20, Comment 1.1). We use the two approximations from the lecture (`final/structure.py`). (i) The _spectral method_ (§1.2): relax $bold(s)$ to real values, take the leading eigenvector $bold(u)$ of $B$, and set $s_i = "sign"(u_i)$. $B$ is dense, so we follow the lecture's aside and give a Lanczos solver only the product $B bold(x) = W bold(x) - (bold(k)^T bold(x) \/ 2m) bold(k)$, which costs $O(n + m)$. (ii) A _greedy heuristic_: the Louvain algorithm @blondel2008louvain, which extends the hill-climbing procedure of §1.1 to any number of groups by repeatedly moving single nodes to the neighboring community that most increases $Q$, then merging communities into super-nodes. Neither method sees a field label.

== Classifiers and evaluation
We use stratified 5-fold cross-validation over the 6,000 seeds, with the same folds for every method, and report macro-F1, the unweighted mean over the $C = 6$ classes of the per-class F1 score:
$ "F1"_"macro" = 1 / C sum_(c = 1)^C (2 P_c R_c) / (P_c + R_c), $
where the precision $P_c$ is the fraction of papers predicted as field $c$ that truly are, and the recall $R_c$ the fraction of papers of field $c$ that are predicted as $c$. A score of 1 is perfect; a stratified random guess scores $1 \/ C approx 0.17$ in expectation.

*Feature-based models* (`final/classify.py`): $k$-nearest neighbors ($k = 15$), multinomial logistic regression, an RBF-kernel SVM, and gradient-boosted trees @friedman2001gbm, all from scikit-learn @pedregosa2011sklearn. Feature importance is the drop in held-out macro-F1 when one feature is randomly permuted @breiman2001rf.

*Neighbor-label vote.* Let $N(v)$ be the set of neighbors of $v$ in $W$. For a held-out seed $v$, with the labels of all held-out seeds $T$ hidden,
$ hat(y)_v = arg max_c sum_(u in N(v) without T) bold(1)[y_u = c], $
falling back to the majority class if no neighbor is labeled. This baseline uses _only_ homophily.

*Graph neural networks* (`final/gnn.py`): two-layer GraphSAGE @hamilton2017graphsage with mean aggregation,
$ bold(h)_v^((ell + 1)) = sigma(Theta_1^((ell)) bold(h)_v^((ell)) + Theta_2^((ell)) 1 / k_v sum_(u in N(v)) bold(h)_u^((ell))), $
where $bold(h)_v^((0))$ is the feature vector of paper $v$, $Theta_1^((ell))$ and $Theta_2^((ell))$ are learned weight matrices, and $sigma$ is the ReLU function. It is implemented in PyTorch Geometric @paszke2019pytorch @fey2019pyg. We train four variants: an MLP with the same features and no edges; GraphSAGE with only log-degrees as input; GraphSAGE with all features; and GraphSAGE with features plus the one-hot fields of all non-held-out papers. For the last variant, each training step hides the label input of the nodes on which the loss is computed, so a node never sees its own label @shi2021unimp. Models are trained with Adam on the training seeds, with early stopping on 10% of them.

= Results

== Citations are strongly assortative by field
On the subgraph induced by the papers of the six fields (225,735 undirected edges), 91% of edges join two papers of the same field, against $sum_c a_c^2 = 0.19$ expected in the configuration model. By @eq:modularity the field partition has modularity $Q = 0.72$, out of a maximum $Q_max = 0.81$, so $Q \/ Q_max = 0.89$. @fig:mixing breaks this down by field. Physics (91%) and Computer Science (86%) are the most self-contained, and Social Sciences the least (74%), with 19% of its citations going to fields outside our six. The two biomedical fields cite each other heavily (8–10%). A force-directed drawing of the best-connected papers (@fig:layout) shows the same structure: fields form visible clusters, with Mathematics split between Physics and Computer Science.

The mixing matrix can also be read as a stochastic block model (Lecture 19, Def. 2.1 and Comment 2.2): the six fields are the blocks, and @fig:mixing estimates, up to normalization, the $6 times 6$ matrix $P$ of edge probabilities between blocks. Its diagonal is far larger than its off-diagonal entries, which is the regime in which the leading eigenvectors of the adjacency matrix carry the block structure (Lecture 21, §3). We return to this when interpreting the hub score.

#figure(
  image("figures/citation_mixing.png", width: 100%),
  caption: [Mixing matrix of the citation graph: share of each field's citations (rows) that go to each field (columns). The strong diagonal is homophily; _Other_ collects cited works outside the six sampled fields.],
) <fig:mixing>

#figure(
  image("figures/network_layout.png", width: 92%),
  caption: [Force-directed layout (Fruchterman–Reingold) of the largest connected component among the 3,000 highest-degree papers, colored by field. Fields form distinct clusters; Physics is the largest and densest.],
) <fig:layout>

== Degree distributions are heavy-tailed in every field
@fig:ccdf shows the cumulative in- and out-degree distributions $P(k)$ of each field's papers. As for the patent-citation network of Lecture 12 (Examples 2.2 and 2.6), the tails are approximately straight on log-log axes. With $k_min = 10$, chosen by eye from @fig:ccdf and above the lecture's rule of thumb $k_min >= 6$, @eq:mle gives $hat(alpha) = 2.81 plus.minus 0.02$ for the in-degree of all papers, close to the $alpha approx 3$ classically reported for citation networks @newman2018networks. By field, $hat(alpha)$ ranges from $2.54 plus.minus 0.05$ (Computer Science) and $2.67 plus.minus 0.04$ (Physics) to $3.16 plus.minus 0.14$ (Social Sciences) and $3.43 plus.minus 0.11$ (Medicine). So fields do differ at the level of the whole distribution. The two fields with the lightest tails are also among the least self-contained in @fig:mixing, plausibly because more of their citations fall outside our sample. These are in-sample degrees and depend on our sampling design. More importantly for classification, a distribution is a property of a field, not of a paper: the curves in @fig:ccdf overlap over their whole range, so the degree of one paper says little about its field.

#figure(
  image("figures/degree_ccdf.png", width: 100%),
  caption: [Cumulative degree distributions $P(k)$ (fraction of papers with degree at least $k$; Lecture 12, Def. 2.3) of the citation graph by field, on log-log axes. Left: in-degree (citations received from sampled papers). Right: out-degree (references to sampled papers). The approximately straight tails indicate power-law behavior.],
) <fig:ccdf>

== Fields differ in individual network features, but with heavy overlap
@fig:metrics compares per-paper features across fields. The clearest difference is team size: median author counts are about 6 for Medicine and Biochemistry/Genetics, 3 for Computer Science and Physics, and 2 for Mathematics and Social Sciences, consistent with @newman2001collab. Social Sciences papers have the lowest clustering and fewest in-sample citations, matching their more outward-looking citation pattern. For every feature, however, the interquartile ranges of different fields overlap substantially, so no single feature separates the fields.

#figure(
  image("figures/node_metrics.png", width: 100%),
  scope: "parent",
  placement: top,
  caption: [Distribution of four per-paper features by field, over all papers in the sample (boxes: interquartile range; whiskers: 1.5 IQR; outliers hidden). Degrees and author counts are on a $log(1 + x)$ scale. Team size separates biomedical fields from mathematics and social science, but every feature overlaps heavily across fields.],
) <fig:metrics>

== Classification
@fig:methods summarizes all methods on identical folds; standard deviations across folds are 0.01–0.02.

*Structure alone carries a real but limited signal (Q1).* Using only the 15 features, macro-F1 rises from $k$NN (0.39) through logistic regression (0.43) and the SVM (0.44) to gradient boosting (0.50), about three times chance (0.15). An MLP with the same inputs scores 0.39. When the same network also averages each paper's features with its neighbors' (GraphSAGE), macro-F1 rises to 0.58. Given $Q \/ Q_max = 0.89$, a neighbor's features are features of (usually) the same field, so this gain is itself a form of homophily, obtained without any label. GraphSAGE with only degrees as input reaches 0.30, so graph shape on its own is weak.

*Homophily dominates (Q3).* The neighbor-label vote, with no learned parameters, reaches 0.73, even though 27% of seeds have no labeled neighbor and fall back to the majority class. Adding neighbor labels to GraphSAGE gives the best result, 0.78: only 0.05 above the vote. The preliminary GNN result in our project proposal (F1 $approx 0.83$, on 100 papers) is consistent with this level, and should be read as a homophily result rather than evidence that structure identifies fields.

#figure(
  image("figures/method_comparison.png", width: 100%),
  caption: [Macro-F1 of every method on the same 5 cross-validation folds of 6,000 seed papers (error bars: s.d. across folds). Blue methods use only network features; orange methods also see the field labels of a paper's neighbors.],
) <fig:methods>

== Which features matter: position, not shape
@tab:ablation removes or isolates one feature group at a time in the gradient-boosting model, and @fig:importance shows permutation importances (Q2). Local structure contributes least: removing clustering and core number costs only 0.01. Removing the _position_ group costs 0.09, the largest drop, and the single most important feature is the hub score (importance 0.21).

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.hline(stroke: 0.6pt),
    table.header([*Feature group*], [*Only this group*], [*All but this group*]),
    table.hline(stroke: 0.4pt),
    [Global (OpenAlex counts)], [0.22], [0.50],
    [Sample degree], [0.30], [0.48],
    [Local (clustering, $k$-core)], [0.26], [0.49],
    [Position (PageRank, hubs/authorities, betweenness)], [0.33], [0.41],
    [Team (authors, institutions)], [0.31], [0.44],
    table.hline(stroke: 0.4pt),
    [All 15 features], table.cell(colspan: 2, align: center)[0.50],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Feature-group ablation for gradient boosting (macro-F1, 5-fold CV; s.d. $<= 0.015$).],
) <tab:ablation>

The hub score's power has a spectral explanation. The hub vector $bold(y)$ is the leading eigenvector of $A^T A$ (Lecture 7, §1.2). $(A^T A)_(i j)$ counts the papers cited by both $i$ and $j$: it is the directed analogue of the neighbors matrix $N = A^2$ that Lecture 9 (§2.1) uses to measure structural equivalence, the notion that two nodes are similar when they have the same neighbors. By homophily $A^T A$ is close to block-diagonal, with one block per field. For a matrix made of weakly coupled blocks, the Perron vector (Lecture 6, Theorem 1.4) concentrates on the block with the largest leading eigenvalue and decays with distance from it; this is the same mechanism by which the eigenvectors of a stochastic block model reveal its blocks (Lecture 21, §3). Here that block is Physics, the largest and densest field (@tab:fields). Consistent with this, the 75th-percentile hub score of Physics seeds is $4.5 times 10^(-6)$, against $10^(-8)$–$10^(-7)$ for Computer Science, Mathematics and Biochemistry/Genetics and below $10^(-10)$ for Medicine and Social Sciences. The hub score therefore acts as a coordinate of _distance from the physics cluster_, i.e. a soft community label. PageRank, whose baseline term $beta bold(1)$ prevents this localization, has almost no importance.

#figure(
  image("figures/feature_importance.png", width: 100%),
  caption: [Permutation importance of each feature for gradient boosting: mean drop in held-out macro-F1 when the feature is shuffled (error bars: s.d. across the 5 folds). Colors give the feature group of @tab:ablation.],
) <fig:importance>

#figure(
  image("figures/confusion_matrix.png", width: 88%),
  caption: [Row-normalized confusion matrix of gradient boosting on the 15 network features (out-of-fold predictions). The largest confusions are between related fields: Biochemistry/Genetics and Medicine, and Computer Science and Mathematics.],
) <fig:confusion>

The confusion matrix (@fig:confusion) shows that errors follow intellectual proximity: 22% of Biochemistry/Genetics papers are predicted as Medicine, and 20% of Computer Science papers as Mathematics. These are the same pairs that cite each other most in @fig:mixing.

== Position is community membership: a direct test
If position features work by encoding community membership, then communities detected _without labels_ should (i) line up with fields, (ii) explain the hub score, and (iii) make the position features redundant. We test all three with the modularity-maximization methods of Lecture 20.

*Communities line up with fields, at a finer scale.* Louvain finds 259 communities among the papers with at least one edge, 71 of them with at least 100 papers, with modularity $Q = 0.89$. This is higher than the $Q = 0.66$ of the field partition on the same graph (papers outside the six fields forming a seventh group), so fields are a good but not the optimal partition. The communities are purer than they are complete: 82% of the six-field papers belong to a community in which their field is the most common one, but each field is spread over many communities (@fig:communities), which keeps the adjusted mutual information between communities and fields at 0.40. Detected communities behave like subfields.

#figure(
  image("figures/community_fields.png", width: 100%),
  caption: [Field composition of the ten largest communities found by greedy modularity maximization (Louvain), which uses no field labels. Most communities are dominated by one field; mixed communities combine the fields that cite each other most in @fig:mixing (Biochemistry/Genetics with Medicine).],
) <fig:communities>

*Communities explain the hub score.* Among seeds, community membership accounts for 89% of the variance of the log hub score, while field accounts for only 11%. The spectral method tells the same story. The leading eigenvector of the modularity matrix $B$ splits the giant component into one group holding 16% of the Physics papers and under 1% of every other field, and a second group holding everything else ($Q = 0.09$). Like the hub vector, the leading eigenvector of $B$ localizes on the dense physics core instead of separating fields evenly, so one spectral bisection is not a useful field classifier, whereas the greedy multi-community search is.

*Communities make position features redundant.* @tab:community repeats the gradient-boosting experiment with the community index as a categorical feature. The community index alone (0.67) beats all 15 structural features together (0.50). Replacing the four position features by the community index raises macro-F1 from 0.50 to 0.68, and adding the position features back changes nothing (0.68). Assigning each held-out seed the most common field of its community, the community analogue of the neighbor vote, scores 0.66. Communities therefore capture most, but not all, of what a paper's immediate neighbors reveal (0.73).

#figure(
  table(
    columns: (1fr, auto),
    align: (left, right),
    table.hline(stroke: 0.6pt),
    table.header([*Inputs to gradient boosting*], [*Macro-F1*]),
    table.hline(stroke: 0.4pt),
    [All 15 features], [0.50],
    [All except position features], [0.41],
    [Community index only], [0.67],
    [Community index instead of position features], [0.68],
    [All 15 features + community index], [0.68],
    table.hline(stroke: 0.4pt),
    [_Community-label vote (no learned model)_], [0.66],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Detected communities as a feature (macro-F1, same 5 folds; s.d. $<= 0.012$). The community index is computed from the graph alone; the classifier learns which fields the communities correspond to from the training seeds.],
) <tab:community>

= Discussion

We separate what we assume, what we observe, and how we interpret it.

*Assumptions.* (i) OpenAlex's primary-topic field is the ground truth. These labels are produced by a classifier that uses a paper's text, venue and citations, so labels and citation structure are not fully independent, which may inflate every method's score, especially the neighbor-based ones. (ii) Seeds are representative of their fields (random sampling within field, 2015–2019, articles with $>= 5$ references). (iii) The one-hop sample preserves the neighborhood structure of seeds. It does not preserve their in-degree: seeds are rarely cited by other sampled papers, which is why in-degree has zero importance. (iv) The configuration model is the right null model for homophily, as in the definition of modularity (Lecture 11).

*Evidence.* On identical folds: features alone reach macro-F1 0.50 (gradient boosting) and 0.58 (GraphSAGE); neighbor labels alone reach 0.73; both together 0.78. Local-structure features add $approx 0.01$; position features add $approx 0.09$; the hub score concentrates on Physics. The field partition has modularity $Q = 0.72$ ($Q \/ Q_max = 0.89$). Communities detected without labels explain 89% of the variance of the log hub score, and the community index replaces the position features with a gain from 0.50 to 0.68.

*Interpretation.* A paper's field is mostly identifiable from _where_ it sits in the citation network, not from the _shape_ of its neighborhood. Features that look structural, such as the hub score or GraphSAGE's aggregated features, succeed largely by encoding community membership; the community-detection experiment supports this reading directly, since an explicit community label does the same job better. In the language of Lecture 19, the citation network is close to a stochastic block model whose blocks are fields, and every successful method is a way of estimating a paper's block. Team size is the one non-positional feature with substantial independent signal, reflecting genuine differences in how disciplines organize research.

*Limitations.* We study six of 26 fields with a single sampling seed and a one-hop sample; results for closely related fields (e.g. Chemistry vs. Materials Science) may be weaker. Betweenness is approximated, GNN training is not bit-for-bit deterministic on GPU (variation $approx 0.01$), and hyperparameters were not tuned. Louvain is a greedy heuristic that only guarantees a local maximum of $Q$ (Lecture 20, Comment 1.2), and we ran it with one random seed. The power-law fits use a $k_min$ chosen by eye and in-sample degrees.

*Future work.* The natural next step is the subfield level (e.g. pure vs. applied mathematics), where homophily should be weaker and local structure may matter more. The detection limit of Lecture 21 (§2) suggests a caveat: modularity maximization merges two communities whose degree sums satisfy $kappa_1 kappa_2 < 2m$, and here $sqrt(2m) approx 725$, so subfields with few sampled citations could not be recovered this way even if they were well separated. Other extensions are more fields and several sampling seeds, to measure sampling variability, and features from the co-authorship network (author degree and clustering).

= Conclusion

Citation networks identify scientific fields well, with macro-F1 up to 0.78 across six fields, but almost all of that power comes from homophily: papers cite their own field (modularity $Q = 0.72$, 89% of its maximum). Using only a paper's own structural properties gives a real but modest signal (0.50, versus 0.15 by chance), driven by team size and by features that, on inspection, encode position in the network rather than local shape: a community label found by modularity maximization replaces them and does better (0.68). For the question "what does a field's citation network look like?", the answer is that different fields look broadly similar locally and differ mainly in which part of the network they occupy.

= Code availability

All code is in the project repository and runs end to end with `uv`:

#block(inset: (left: 0.6em))[
  #set text(7.4pt)
  #set par(first-line-indent: 0pt)
  `final/ingest.py` — sample seeds and cited works from OpenAlex \
  `final/visualize.py` — exploratory figures and @tab:fields \
  `final/features.py` — the 15 per-paper features \
  `final/classify.py` — feature models, neighbor vote, ablation \
  `final/gnn.py` — MLP and GraphSAGE variants \
  `final/structure.py` — degree tails, modularity, community detection \
  `final/results_figure.py` — @fig:methods
]

Network measures use NetworkX @hagberg2008networkx.

#v(0.6em)
#set text(7.4pt)
#set par(justify: false)
#bibliography("refs.bib", title: [References], style: "pnas.csl")
