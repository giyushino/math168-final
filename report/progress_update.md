
Team Member Names: 
Tyler Do, Andrew Suh, Allan Zhang


Abstract
We intend to study how citations and collaborations differ from field to field. Certain disciplines might have a large number of solo authors with a very short citation list, while other domains require larger teams and builds from many previous works. We would like to see if a paper’s field can be identified from just their network properties. If this is the case, we’d like to narrow down which properties matter most. Using OpenAlex, an index of scholarly works, we will build a citation network between papers, which each paper labeled by its OpenAlex field.  From this, we will use classifiers that use selected network features, such as degree, centralities, and clustering coefficients, combined with methods like k-nearest neighbors. We also want to compare this against graph neural networks that we train directly on the graph data. 


Dataset and Analysis Description
We want to analyze the citation-author network, which has an index of publications with attributed authors, citation relationships, as well as fields/subfields/topics. We are considering using OpenAlex, which is accessible on Python: https://help.openalex.org/api/. It has over 250 million works, containing the authors, citations lists, and topics. The topics are split into a four level hierarchy, starting from domain, and working down to field, subfield, and topic.  

As for some initial observations, mathematics papers have a low number of authors, hovering at around 2. Biochemistry and medicine have double that, with around 5 to 6 authors on average. Additionally, we see strong citation homophily (as expected), where roughly 70% of cited papers are from the same field as the citing paper. 


Project Outline
Set up GitHub repository for sharing; load in dataset with API key, parse dataset, and conduct preliminary analyses, such as sampled degree distributions of specific fields, and understand general features of the citation network.(Complete)
Sample portions of the network from each field.
Plot degree distributions by field.
Calculate network statistics by field.
Determine if ML classification algorithms can use node statistics alone (i.e. degree, centrality, clustering coefficients, etc.) to effectively predict field:
Set up feature space: [in-degree, out-degree, total references, log citation count, number of authors, number of institutions, PageRank, betweenness, hub score, authority score, clustering coefficient, k-core number, average neighbor degree]
Conduct kNN algorithm on this feature space; see how well it classifies fields
Conduct more involved ML algorithms (ex: Support Vector Machine) over this feature space; see how well it classifies fields
Determine if classification algorithms can use the citation graph itself to effectively predict field:
Conduct kNN on the graph itself 
Conduct GNN on the graph itself
Explore other graph-based classification methods that don’t use feature spaces.
Conduct the above algorithms at differing levels of the discipline hierarchy (i.e. fields vs. sub-fields vs. topics). Compare accuracy/F1 score at differing levels.
For instance, can node statistics predict fields or subfields more effectively?
Prepare project presentation slides / figures.
Prepare a final report on Typst.



Division of Labor / Work Already Completed

Even though we’ve listed broad divisions of labor below, we’ll probably still be collaborating and overlapping heavily on these efforts. 

Tyler Do: Loaded in preliminary data; produced figures of degree distribution and statistics for differing fields. Interpreted qualitatively if these differences would be enough to classify them differently. Helped write the project outline and dataset description. Found more citations for the Python methods used (PyTorch, scikit-learn), as well as some previous studies of the citation network. Will make figures / citations / presentation slides / write and edit final report.

Andrew Suh: Performed preliminary tests with KNN and GNN on 100 different randomly selected papers among the 5 fields: Arts and Humanities, Computer Science, Economics, Medicine, Physics in an attempt to predict the paper's academic fields. Helped write the project outline. Will develop the Python data analysis workflow. 

Allan Zhang: Initialized the Github repo and Python environment, helped with preliminary data analysis and writing this document. Will type up the final report in Typst (mathematical typesetting language)



Model
F1 (Combines Precision + Recall for field)
Random Guess
0.1
kNN (k=15)
0.7
GNN (300 epochs)
0.83





Citations:

Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv. https://arxiv.org/abs/2205.01833

Newman, M. E. J. (2001). The structure of scientific collaboration networks. Proceedings of the National Academy of Sciences, 98(2), 404–409. https://doi.org/10.1073/pnas.98.2.404 

Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12(85), 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html   
Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems, 32, 8024–8035. https://papers.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html 

Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring Network Structure, Dynamics, and Function Using NetworkX. Proceedings of the 7th Python in Science Conference, 11–15. https://networkx.org/documentation/stable/ 



