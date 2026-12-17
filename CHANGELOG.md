# Change log

## Version 2.2.1

- pandas 3 is supported; the `pandas<3` upper bound is removed

### Fixed

- Opening a database built with OMAmer <= 0.2.3 throws an error


## Version 2.2.0

This release contains significant performance optimizations and new features:
3Di support and sequence masking.

### Added: 3Di support

This release merges in an experimental support for the 3Di sequences. 3Di sequences
can be provided together with the input protein sequences to be indexed and searched.
It has been in development for a long time in parallel with the main branch. We have 
not finished our work on 3Di support, so this functionality may change in future. 

Main commands:
- `mkdb` takes optional `--structures` to index 3Di sequences.
  OMA browser structure file (`OmaServer.structure.h5`) for a browser build,
  or FASTA files with the protein ids for an OrthoXML build. 
  Every selected protein needs a 3Di sequence.
- `search -s/--structure` takes the 3Di sequences of the queries 
  (same ids, in the same order as `--query`); the database must have a 3Di index.
- `search --search_mode`: `auto`, `seq` (classic search), `ss` (3Di only), 
  `sqs` (sequence, then 3Di if no hit), and other experimental options. 
  `auto` corresponds to the best-performing combination of sequence and structure.
- The output file contains a new column `modality` describing what was 
  used to place the query.

### Added: sequence masking

Added low complexity and repeat masking at indexing time and search time.
Tantan, a custom SEG-like algorithm, and combination of these is supported.

- `search --seq_mask` supports `none`, `tantan`, `seg`, `tantan+seg`.
  3Di queries are not masked.


### Changed

- Optimized search kernel: faster candidate family selection and filters.
- Switched from the Loader's algorithm for binomial tail computation (Rmath4) to an 
  in-house implementation in numba. Experiments showed we win some time 
  while staying accurate.
- `mkdb`: reimplemented k-mer counting, dropped `pysais` and suffix arrays. Improved RAM usage
  for indexing.
- `mkdb` stores the HOGs of a family level in a fixed order, so repeated builds
  of the same input produce identical databases
- `search --include_extant_genes` no longer reloads the database tables for
  every result row, which made it very slow on large databases
- `mkdb --orthoxml` reads the species tree from the `<taxonomy>` of the
  OrthoXML file (OrthoXML >= 0.5) if `--species_tree` is not given
- Switched to `Bio.Phylo` from `ete3`
- Added support for numpy 2
- Python>=3.10 is now required (support for Python 3.8 and 3.9 is dropped)

### Fixed

- Fixed #52: `mkdb` stops with an error if taxon names below the root taxon are not
  unique or a taxon has no name (#52).
- Fixed a bug leading to `mkdb` running out of memory on HOGs 
  with a duplication nested directly in another duplication, 
  e.g. FastOMA output. Sometimes an intermediate HOG such as `HOG:1.1a` 
  is missing for `HOG:1.1a.1a`, which led to an infinite loop.
- `mkdb --orthoxml` adds the taxonomic levels that a HOG spans implicitly, as
  pyoma does for the OMA browser. A subHOG now starts at the level of the
  duplication that created it, and nested duplications get their intermediate
  HOG, so FastOMA output gives the same database as the OMA browser build
- `mkdb --orthoxml` stores the NCBI taxon ids of the OrthoXML species
- Fixed a bug in `mkdb --reduced_alphabet` building a wrong k-mer table.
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


### Development options

- Added `mkdb --seq_max_df` / `--ss_max_df`: k-mers
  found in more families than this are ignored.
- Added `mkdb --seq_min_distinct` / `--ss_min_distinct`
  k-mers with fewer distinct letters are ignored at search. 
- Added `search --seq_kmer_df_exponent` / `--ss_kmer_df_exponent`:
  development option to rescale the binomial hit probabilities. 
- `search --family_selection choose_scored`: the candidates with a
  positive score are ranked by normcount and only the top family is tested.
- `mkdb --exclude_families` leaves the given root HOGs (ids of
  `OmaServer.h5`) out of a browser build.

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