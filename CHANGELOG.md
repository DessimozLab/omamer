# Changelog


## Version 2.3.0

This release introduces significant performance optimizations, 
experimental support for 3Di sequences, and sequence masking.

### Added: 3Di support

OMAmer now supports indexing and searching 3Di sequences 
alongside amino-acid sequences. This functionality is experimental 
and may change in future releases.

- `mkdb --structures` indexes 3Di sequences alongside protein sequences. 
It accepts an OMA browser structure file (OmaServer.structure.h5) for an 
OMA browser build, or FASTA files for an OrthoXML build. Every indexed 
protein must have a corresponding 3Di sequence.

- `search -s/--structure` takes the 3Di sequences of the queries, 
with the same identifiers and in the same order as `--query`. 
The database must contain a 3Di index.

- `search --search_mode` controls how amino-acid and 3Di sequences 
are used: `seq` (classic search), `ss` (3Di only), 
`sqs` (sequence search followed by 3Di if no hit is found), 
`auto` (best-performing combination), and other experimental modes.

The search output contains a new modality column indicating which modality was used to place the query.

### Added: sequence masking

`mkdb --seq_mask` enables low-complexity and repeat masking before indexing. 
Supported methods are `none`, `tantan`, `seg` (a custom SEG-like algorithm), and `tantan+seg`.

`search --seq_mask` controls query sequence masking. Development option; 
please use `mkdb --seq_mask` instead. By default, it uses the masking method 
recorded in the database, or none for databases built before `2.3.0`.

3Di sequences are not masked.


### Changed

- Optimized search kernel: faster candidate family selection and filters.
- Replaced Loader's algorithm for binomial tail computation (Rmath4) 
with a faster in-house implementation in Numba, while maintaining numerical accuracy.
- Reimplemented k-mer counting in `mkdb` without suffix arrays, 
reducing memory usage during indexing and removing the pysais dependency.
- `mkdb` builds the protein table in batches for OMA browser databases, 
substantially reducing build time for large taxonomic ranges.


### Fixed

- The species tree reader now handles double-quoted taxon names, 
as found in the OMA browser All.May2026 species tree.
- `mkdb --orthoxml` no longer assigns genes to the wrong species 
when their gene identifiers do not form contiguous ranges ordered by species.
- With `--reduced_alphabet`, search incorrectly sanitized queries using 
the reduced alphabet, replacing valid amino acids and lowercase letters with X.
- search no longer counts k-mers containing X towards the query's total number of k-mers.
- `search -n` no longer reads beyond array bounds when fewer than the 
requested number of families are found.


### Development options

- `mkdb --seq_max_df / --ss_max_df`: ignore k-mers occurring in more than the 
specified number of families.
- `mkdb --seq_min_distinct / --ss_min_distinct`: ignore k-mers containing fewer
than the specified number of distinct letters at search time.
- `search --seq_kmer_df_exponent / --ss_kmer_df_exponent`: rescale family null 
hit probabilities based on the query's mean k-mer document frequency.
- `search --family_selection choose_scored`: rank candidates with positive 
scores by normcount and test the top-ranked family.
- `mkdb --exclude_families`: exclude the specified root HOGs from an OMA browser build.


## Version 2.2.1

- pandas 3 is supported; the `pandas<3` upper bound is removed

### Fixed

- Opening a database built with OMAmer <= 0.2.3 throws an error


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