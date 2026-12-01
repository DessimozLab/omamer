
# Change log

## Unreleased

### Added

- `mkdb --structures` indexes the 3Di sequences of the proteins as well: the
  OMA browser structure file (`structure/structure_db-full.h5`) for a browser
  build, or FASTA files with the protein ids for an OrthoXML build. Every
  selected protein needs a 3Di sequence. The 3Di index is stored as
  `/Index/SSTableIndex`, `SSTableBuffer`, `SSFamilyProbability` and
  `SSHOGProbability`.
- `mkdb --seq_max_df` / `--ss_max_df` (defaults 0, no cap, and 1000): k-mers
  found in more families than this are ignored in the family and HOG
  probabilities and at search. `mkdb --seq_min_distinct` / `--ss_min_distinct`
  (defaults 0, off, and 3): k-mers with fewer distinct letters are ignored at
  search. The four settings are stored in the database.
- `mkdb --exclude_families` leaves the given root-HOGs (ids of
  `OmaServer.h5`) out of a browser build, e.g. to obtain queries without a
  family for benchmarks.
- `search -s/--structure` takes the 3Di sequences of the queries (same ids, in
  the same order as `--query`); the database needs a 3Di index.
- `search --search_mode`: `seq`, `ss` (3Di only), `sqs` (sequence, then 3Di
  alone for the queries without a significant family), `sum` (the sequence and
  3Di family scores summed, the 3Di score weighted by `--ss_weight`) and
  `hybrid` (sequence, then the summed score for the queries without a
  significant family). `auto` (default): `hybrid` with both inputs, else the
  one given. `--summed_alpha` (default: `--family_alpha`) is the threshold of
  summed scores. The output has a new column `modality`.
- `search --family_selection choose_scored` (default): the candidates with a
  positive score are ranked by normcount and only the top family is tested.
  `filter` is the previous rule (test every candidate, rank the significant
  ones).
- `search --seq_kmer_df_exponent` / `--ss_kmer_df_exponent` (defaults 0, off):
  the binomial hit probability of a family is scaled to p_F * (m / m0)^b, with
  m the mean document frequency (number of families) of the query's k-mers
  and m0 the reference (`--*_kmer_df_reference`; default: the posting-weighted
  mean of the index). With `choose_scored`, the candidates and their ranking
  use p_F and only the test of the chosen family (and of the further families
  of `-n`) uses the scaled probability; with `filter`, every candidate is
  tested with it; in summed scores (`sum`, `hybrid`), every candidate is scored
  with it. Queries made of common k-mers then need more hits.
- `search --seq_mask` (default `none`): masks tandem repeats (`tantan`),
  low-entropy windows (`seg`) or both (`tantan+seg`) of the query sequences
  before their k-mers are counted. 3Di queries are not masked.

### Changed

- The default search is `--family_selection choose_scored`. With the default
  `--seq_kmer_df_exponent 0` and `--seq_mask none`, its results are those of
  2.2.0, except for queries with X (see Fixed). The previous rule is
  `--family_selection filter`.
- Faster search: the k-mers are counted in two passes (HOG counts only for the
  families that are placed), and the coverage and count filters and the
  significance bound are applied while scoring. The binomial tail is computed
  in numba; Rmath4 is no longer needed.
- Support numpy 2 (numpy >= 1.26 and pytables >= 3.10.1 are now required)
- Python >= 3.10 is now required (support for Python 3.8 and 3.9 is dropped,
  as pytables >= 3.10 no longer supports them)
- `mkdb` stores the HOGs of a family level in a fixed order, so repeated builds
  of the same input produce identical databases
- `search --include_extant_genes` no longer reloads the database tables for
  every result row, which made it very slow on large databases
- CI runs the test suite with Python 3.12 and 3.14 and with numpy 1 and 2,
  including search results checked against golden files
- `mkdb --orthoxml` adds the taxonomic levels that a HOG spans implicitly, as
  pyoma does for the OMA browser. A subHOG now starts at the level of the
  duplication that created it, and nested duplications get their intermediate
  HOG, so FastOMA output gives the same database as the OMA browser build
- The species tree is read with Bio.Phylo instead of ete3, so ete3 (and
  `six` and `legacy-cgi`, which it needed) is no longer a dependency. Numeric
  internal node names (e.g. NCBI taxon ids) and quoted names are kept as they
  are; the resulting databases are the same as before.
- `mkdb --orthoxml` reads the species tree from the `<taxonomy>` of the
  OrthoXML file (OrthoXML >= 0.5) if `--species_tree` is not given

### Fixed

- `mkdb` stops with an error if taxon names below the root taxon are not
  unique or a taxon has no name (#52). Duplicate names were merged into one
  taxon, or made a taxon its own parent, so that `mkdb` looped forever.
  Names may still repeat outside the root taxon, e.g. in an NCBI taxonomy.
- `mkdb` no longer runs out of memory on HOGs with a duplication nested
  directly in another duplication (e.g. FastOMA output), where an intermediate
  HOG such as `HOG:1.1a` is missing for `HOG:1.1a.1a`. Such HOGs were made
  their own parent, so the k-mer table computation looped forever.
- `mkdb --orthoxml` stores the NCBI taxon ids of the OrthoXML species
- `mkdb --reduced_alphabet` built a wrong k-mer table: k-mers that are equal
  in the reduced alphabet, but not in the original sequences (e.g. `AS` and
  `AT`), were stored as several runs, with duplicate and too specific HOG
  entries. Searches with such databases placed many queries in the wrong
  family. Databases built with `--reduced_alphabet` must be rebuilt.
- The species tree reader handles double-quoted taxon names, as in the OMA
  browser `speciestree.nwk`; it failed on the All.May2026 tree.
- `mkdb --orthoxml` assigned genes to the wrong species when the gene ids of a
  species are not one contiguous range in the order of the species.
- With `--reduced_alphabet`, `search` sanitised the queries with the reduced
  alphabet, which turned S, T, N, Q, Y, V, R, M and lower-case letters into X.
- `search` no longer counts k-mers that contain X towards the query's number
  of k-mers.
- `search -n` larger than 1 filled the unused family ranks with memory read
  past the end of an array (the rows were filtered out of the output).
- `mkdb` from the OMA browser fills the protein table in batches (one append
  per protein took about an hour for LUCA).

## Version 2.1.2

### Fixed

- An important bugfix to the search function producing invalid results in 2.1.1: #57
- Fixed incompatibility with python 13 (#53) 
- Fixed a crash when empty fasta if provided (#58)


### Changed

- Updated dependencies to Github actions

## Version 2.1.1

- Performance improvements to the mkdb command with orthoxml input
- Added a check for non-unique protein IDs in the input fasta files. Now it gives a more informative error message
- fixed #49

## Version 2.1.0
- Significant improvements to classification speed 

## Version 2.0.4
- Fixes issue #34 (numpy2 incompatibility)
- Experimental support to build omamer databases from orthoxml/fasta files
- Updated github action to latest versions

## Version 2.0.3
- Fixes issue #30
- Update github action to latest versions

## Version 2.0.2
- changed method for hiding taxa in build process. Now takes a file containing taxa to hide on separate lines.
- checks and improved feedback for root taxon and requested taxa to hide.
- root taxon set by default to the root level in speciestree.nwk (previously hard-coded to default to LUCA)

## Version 2.0.1
 - remove dependency for filehash library
 - return better error message if build dependencies are not met, but trying to building an omamer database
 - minor fixes

## Version 2.0.0
 - Major update of database format and search code to improve overall memory useage. Most standard runs with LUCA-level database will run on a machine with 16GB RAM.
 - Update to the scoring algorithm for root-level HOG / family assignments, to allow for significance testing. This estimates a binomial distribution for each family, so that we can compute the probability of matching at least as many k-mers as we have observed by chance, for each family that has a match to a given query.
 - UX improvements - more feedback during interactive search runs, whilst maintaining small log files.

## Version 0.2.5
 - Fixes an issue when storing the pre-conputed statistics

## Version 0.2.4
 - Improved loading time for standard search by pre-computing statistics
 - Adding new command line option "info" to show the metadata of the 
   dataset used to build the omamer database.
   

## Version 0.2.2
 - Automated deployment to PyPI
 - Removed PyHAM dependency

## Version 0.2.0
 - Added ``--min_fam_completeness``, ``--logic``, ``--score`` and ``--reference_taxon`` options
 - New output format
 - Debugging

## Version 0.1.2 - 0.1.3
 - Debugging

## Version 0.1.0
 - Added hidden_taxa and threshold arguments

## Version 0.0.1
 - Initial release