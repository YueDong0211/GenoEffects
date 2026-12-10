# Input guide

For a direct association fit, run `genoeffects effects --genotypes genotypes.tsv --phenotypes traits.tsv --encoding dosage --validate`. Use `binary` for carrier status and `categorical` for allele labels. Validation checks the files and declared encoding before fitting. Use `genoeffects method --list` to find the independent methods available in this installation. For unshrunk GWAS estimates and sampling standard errors, use `genoeffects summary-effects`. For orthogroups or pairwise gene-tree evidence, use `genoeffects orthogroups`. The wider project also has workstation import routes for sequence reads, assemblies and external GWAS files. These are listed below to identify the additional evidence required for each analysis.

## Genotype values and effect units

Declare what each cell measures before fitting a model. A column containing 0 to 4 could encode a tetraploid allele count or five unordered labels. The largest observed value cannot establish ploidy.

| Observation | Accepted representation | Interpretation |
| --- | --- | --- |
| Carrier status | 0 for absent, 1 for present | A one-unit contrast compares carriers with noncarriers. The mean is the carrier fraction. |
| Allele count | An integer from 0 to the declared ploidy \(P\) | An additive coefficient is expressed per extra copy of the counted allele. |
| Expected allele count | A finite dosage from 0 to \(P\), including fractional values | The coefficient is per unit of expected dosage. Use a route that accepts fractional dosages. |
| Unordered category | Literal labels such as A, C, G, T or Hap1, Hap2 | A category indicator compares one label with the other observed labels at that locus. All indicators derived from a missing call stay missing. |

For the block GLM, declare a fixed ploidy from 1 to 127. At a biallelic VCF site, GT must have exactly \(P\) allele indices of 0 or 1. Partial calls, an incompatible allele index or a ploidy mismatch yield a missing call and a diagnostic. In DS mode, supply the expected ALT count. The importer keeps fractional dosage and does not substitute GT for a missing DS. Other model adapters can require diploid input. The individual-level effects route accepts integer diploid counts in dosage mode.

For observed samples \(O_j\) at biallelic locus \(j\), the counted-allele frequency is \(\widehat f_j=\sum_{i\in O_j}g_{ij}/(P|O_j|)\), and the minor-allele frequency is \(\min(\widehat f_j,1-\widehat f_j)\). An entirely missing locus has no frequency estimate. This calculation requires copy counts or expected copy counts. Applying it to a carrier indicator changes the quantity being estimated.

In categorical mode, labels such as A/G and G/A remain distinct unless harmonised before import. Declare any equivalences, missing markers and the reference assembly. A genuine zero is an observed value. Retain the original material identifiers and check the number of matched samples at import. [VCF specification](https://samtools.github.io/hts-specs/VCFv4.5.pdf)
