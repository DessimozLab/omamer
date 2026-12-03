"""
    OMAmer - tree-driven and alignment-free protein assignment to sub-families

    (C) 2024-2025 Nikolai Romashchenko <nikolai.romashchenko@unil.ch>
    (C) 2022-2023 Alex Warwick Vesztrocy <alex.warwickvesztrocy@unil.ch>
    (C) 2019-2021 Victor Rossier <victor.rossier@unil.ch> and
                  Alex Warwick Vesztrocy <alex@warwickvesztrocy.co.uk>

    This file is part of OMAmer.

    OMAmer is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OMAmer is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with OMAmer. If not, see <http://www.gnu.org/licenses/>.
"""


def main():
    from argparse import (
        ArgumentParser,
        HelpFormatter,
        _SubParsersAction,
        FileType,
        ArgumentDefaultsHelpFormatter,
    )
    from tables import PerformanceWarning
    import logging
    import multiprocessing as mp
    import os
    import sys
    import warnings

    from . import __version__, __copyright__
    from ._runners import mkdb_oma, search, info_db

    class NoSubparsersMetavarFormatter(HelpFormatter):
        def _format_action(self, action):
            result = super()._format_action(action)
            if isinstance(action, _SubParsersAction):
                # fix indentation on first line
                return "%*s%s" % (self._current_indent, "", result.lstrip())
            return result

        def _format_action_invocation(self, action):
            if isinstance(action, _SubParsersAction):
                # remove metavar and help line
                return ""
            return super()._format_action_invocation(action)

        def _iter_indented_subactions(self, action):
            if isinstance(action, _SubParsersAction):
                try:
                    get_subactions = action._get_subactions
                except AttributeError:
                    pass
                else:
                    # remove indentation
                    yield from get_subactions()
            else:
                yield from super()._iter_indented_subactions(action)

    def get_thread_count():
        if hasattr(os, "sched_getaffinity"):
            #  works for schedulers, e.g., slurm
            return len(os.sched_getaffinity(0))
        else:
            return mp.cpu_count()

    desc = "OMAmer - tree-driven and alignment-free protein assignment to sub-families."
    parser = ArgumentParser(
        formatter_class=NoSubparsersMetavarFormatter,
        prog="omamer",
        description=desc,
        epilog=__copyright__,
    )
    parser.add_argument(
        "--version",
        "-v",
        action="version",
        help="Show version and exit.",
        version=__version__,
    )

    subparsers = parser.add_subparsers(title="Commands")

    mkdb_parser = subparsers.add_parser(
        "mkdb",
        formatter_class=ArgumentDefaultsHelpFormatter,
        help="Build a database.",
        description="Build a database, by providing an OMA HDF5 database file [BROWSERBUILD] or OrthoXML + FASTA + Newick files [OXMLBUILD].",
    )
    mkdb_parser.set_defaults(func=mkdb_oma)
    mkdb_parser.add_argument(
        "-d", "--db", required=True, help="Path to new database (including filename)."
    )
    mkdb_parser.add_argument(
        "-t",
        "--nthreads",
        default=1,
        type=int,
        choices=range(get_thread_count() + 1),
        help="Number of threads to use",
    )
    mkdb_parser.add_argument(
        "--min_fam_size",
        default=6,
        help="Only root-HOGs with a protein count passing this threshold are used.",
        type=int,
    )
    mkdb_parser.add_argument(
        "--min_fam_completeness",
        default=0.5,
        help="Only root-HOGs passing this threshold are used. The completeness of a HOG is defined as the number of observed species divided by the expected number of species at the HOG taxonomic level",
        type=float,
    )
    mkdb_parser.add_argument(
        "--logic",
        default="OR",
        help="Logic used between the two above arguments to filter root-HOGs. Options are AND or OR.",
        choices=["AND", "OR"],
    )
    mkdb_parser.add_argument(
        "--root_taxon",
        required=False,
        help="HOGs defined at, or descending from, this taxon are uses as root-HOGs. Default is the top level in species tree.",
    )
    mkdb_parser.add_argument(
        "--hidden_taxa",
        required=False,
        help="Optional -- path to a file giving a list of taxa to hide the proteins during index creation only. HOGs will still exist in the database, but it will not be possible to place to them. Names must match EXACTLY to those in the given newick species tree.",
        type=FileType("r"),
    )
    mkdb_parser.add_argument(
        "--exclude_families",
        required=False,
        help="Optional -- path to a file with OMA root-HOG ids (e.g. HOG:E0789753, the ids of OmaServer.h5), one per line. These families and all their sub-HOGs are left out of the database, e.g. to obtain queries without a family for benchmarks. [BROWSERBUILD]",
        type=FileType("r"),
    )
    # mkdb_parser.add_argument(
    #    "--species", default="", help="Alternatively to --hidden_taxa, provide a file with species offsets in sp_tab (tmp option for scaling experiment)", type=str
    # )
    mkdb_parser.add_argument(
        "--reduced_alphabet",
        default=False,
        action="store_true",
        help="Use reduced alphabet from Linclust paper.",
    )
    mkdb_parser.add_argument("--k", default=6, help="k-mer length", type=int)
    for modality, name, default in (("seq", "amino-acid", 0), ("ss", "3Di", 3)):
        mkdb_parser.add_argument(
            "--{}_min_distinct".format(modality),
            default=default,
            type=int,
            help="Ignore {} k-mers with fewer than this many distinct letters "
            "(low complexity) at search; stored in the database. 0: no mask."
            .format(name),
        )
    for modality, name, default in (("seq", "amino-acid", 0), ("ss", "3Di", 1000)):
        mkdb_parser.add_argument(
            "--{}_max_df".format(modality),
            default=default,
            type=int,
            help="Ignore {} k-mers that occur in more than this many families "
            "in the family and HOG probabilities and at search; stored in the "
            "database. 0: no cap.".format(name),
        )
    mkdb_parser.add_argument(
        "--seq_mask",
        choices=("tantan+seg", "tantan", "seg", "none"),  # query_mask.SEQ_MASKS
        default="none",
        help="Masking of the amino-acid sequences before their k-mers are "
        "indexed: 'tantan' masks tandem repeats (tantan, protein defaults), "
        "'seg' masks low-complexity regions (12-residue windows with Shannon "
        "entropy <= 2.2 bits, extended over adjacent windows <= 2.5 bits), "
        "'tantan+seg' applies both, in this order. k-mers with masked "
        "residues are left out of the index and of the family and HOG "
        "probabilities. The masking is recorded in the database, and the "
        "search masks the queries the same way. 3Di sequences are not masked.",
    )
    mkdb_parser.add_argument(
        "--oma_path",
        help="Path to OMA browser release (must include OmaServer.h5 and speciestree.nwk). [BROWSERBUILD]",
    )
    mkdb_parser.add_argument(
        "--orthoxml",
        help="Path to OrthoXML file containing HOGs. [OXMLBUILD]",
        type=FileType("r")
    )
    mkdb_parser.add_argument(
        "--species_tree",
        help="Path to newick file containing species tree. Optional if the OrthoXML file contains the taxonomy (OrthoXML >= 0.5). [OXMLBUILD]",
        type=FileType("r")
    )
    mkdb_parser.add_argument(
        "--sequences",
        nargs='*',
        help="Paths to sequence files (1 or multiple, only for non-browser build). [OXMLBUILD]",
        type=FileType("r")
    )
    mkdb_parser.add_argument(
        "--structures",
        nargs='*',
        help="Optional -- 3Di sequences of the proteins, to index them as well: the OMA browser structure HDF5 file (exactly one) [BROWSERBUILD], or FASTA files with the ids of the sequence files (1 or multiple) [OXMLBUILD].",
        type=FileType("r")
    )
    mkdb_parser.add_argument(
        "--log_level",
        default="info",
        choices=["debug", "info", "warning"],
        help="Logging level.",
    )

    search_parser = subparsers.add_parser(
        "search",
        formatter_class=ArgumentDefaultsHelpFormatter,
        help="Search an existing database.",
        description="Search for protein sequences and/or their 3Di sequences, given in FASTA format, against an existing database.",
    )
    search_parser.set_defaults(func=search)
    search_parser.add_argument(
        "-d",
        "--db",
        required=True,
        help="Path to existing database (including filename).",
    )
    search_parser.add_argument(
        "-q",
        "--query",
        help="Path to FASTA formatted sequences",
        type=str,
    )
    search_parser.add_argument(
        "-s",
        "--structure",
        help="Path to FASTA formatted 3Di sequences of the queries (same IDs, "
        "in the same order). Requires a database with a 3Di index.",
        type=str,
    )
    search_parser.add_argument(
        "--search_mode",
        choices=("auto", "seq", "ss", "sqs", "sum", "hybrid"),
        default="auto",
        help="Query strategy: 'seq' the sequence, 'ss' the 3Di, 'sqs' the "
        "sequence, then the 3Di alone for the queries without a significant "
        "family, 'sum' the sum of the sequence and 3Di family scores (each "
        "modality scores its candidates as with --family_alpha 1, "
        "--summed_alpha then applies to the sum; subfamilies are placed with "
        "the sequence when it has the family as a candidate, else with the "
        "3Di), 'hybrid' the sequence, then the sum for the queries without a "
        "significant sequence family (their 3Di is searched only then). "
        "'auto': 'hybrid' when both --query and --structure are given, else "
        "the one given.",
    )

    search_parser.add_argument(
        "--threshold",
        default=0.10,
        type=float,
        help="Threshold applied on the OMAmer-score that is used to vary the specificity of predicted HOGs. The lower the theshold the more (over-)specific predicted HOGs will be.",
    )
    search_parser.add_argument(
        "--family_alpha",
        default=1e-6,
        type=float,
        help="Significance threshold used when filtering families.",
    )
    search_parser.add_argument(
        "--summed_alpha",
        type=float,
        default=None,
        help="Significance threshold on the summed sequence + 3Di scores "
        "(--search_mode sum and the second stage of hybrid). Default: "
        "--family_alpha.",
    )
    search_parser.add_argument(
        "--ss_weight",
        type=float,
        default=0.5,
        help="Weight w of the 3Di score in summed scores (--search_mode sum "
        "and hybrid): a family is placed when E_seq * E_3Di^w <= "
        "--summed_alpha, with E the per-query E-values of the family.",
    )
    search_parser.add_argument(
        "--family_selection",
        choices=("filter", "choose_scored"),
        default="filter",
        help="How the family of a query is selected. 'filter' tests every "
        "candidate family and ranks the significant ones by normcount. "
        "'choose_scored' ranks the candidates with a positive score by "
        "normcount and places the query only when its top family is "
        "significant.",
    )
    for modality, name, exponent in (("seq", "amino-acid", 0.0), ("ss", "3Di", 0.0)):
        search_parser.add_argument(
            "--{}_kmer_df_exponent".format(modality),
            type=float,
            default=exponent,
            help="{} k-mers: the null hit probability p_F of a family is "
            "scaled to p_F * (m / m0) ** b, with b this value, m the mean "
            "document frequency (number of families) of the query's k-mers and "
            "m0 the reference (--{}_kmer_df_reference). With --family_selection "
            "choose_scored, the candidates and their ranking use p_F and only "
            "the test of the chosen family (and of the further families of -n) "
            "uses the scaled probability; with filter, every candidate is "
            "tested with it; in summed scores (--search_mode sum and hybrid), "
            "every candidate is scored with it. Queries made of common k-mers "
            "then need more hits to be significant. 0: off.".format(
                name, modality
            ),
        )
        search_parser.add_argument(
            "--{}_kmer_df_reference".format(modality),
            type=float,
            default=None,
            help="The reference m0 of --{}_kmer_df_exponent. Default: the "
            "posting-weighted mean document frequency (number of families) of "
            "the index's k-mers.".format(modality),
        )
    search_parser.add_argument(
        "--seq_mask",
        choices=("tantan+seg", "tantan", "seg", "none"),  # query_mask.SEQ_MASKS
        default=None,
        help="Masking of the query sequences before their k-mers are counted "
        "(see mkdb --seq_mask). Default: the masking of the database's "
        "sequences, which is recorded in the database and which a different "
        "value may not override; 'none' for a database without this record "
        "(built before 2.3.0), whose queries alone are then masked. 3Di "
        "queries are not masked.",
    )
    search_parser.add_argument(
        "-fo",
        "--family_only",
        action="store_true",
        help="Set to only place at family level. Note: subfamily_medianseqlen in results is for the family level.",
    )
    search_parser.add_argument(
        "-n",
        "--top_n_fams",
        default=1,
        type=int,
        help="Number of top level families to place into. By default, placed into only in the best scoring family.",
    )

    search_parser.add_argument(
        "--reference_taxon",
        help="The placement is stopped when reaching the reference taxon (must exist in the OMA database).",
    )

    search_parser.add_argument(
        "-o",
        "--out",
        help="Path to output. If not set, defaults to stdout",
        type=FileType("w"),
    )
    search_parser.add_argument(
        "--include_extant_genes",
        action="store_true",
        help="Include extant gene IDs as comma separated entry in results.",
    )
    search_parser.add_argument(
        "-c",
        "--chunksize",
        default=10000,
        type=int,
        help="Number of queries to process at once.",
    )
    search_parser.add_argument(
        "-t",
        "--nthreads",
        default=1,
        type=int,
        choices=range(get_thread_count() + 1),
        help="Number of threads to use",
    )
    search_parser.add_argument(
        "--log_level",
        default="info",
        choices=["debug", "info", "warning"],
        help="Logging level.",
    )
    search_parser.add_argument("--silent", action="store_true", help="Silence output")

    info_parser = subparsers.add_parser(
        "info",
        help="Show metadata about an omamer database.",
        description="Show metadata about an existing omamer database",
    )

    info_parser.set_defaults(func=info_db)
    info_parser.add_argument(
        "-d",
        "--db",
        required=True,
        help="Path to an existing database (including filename).",
    )

    args = parser.parse_args()
    if hasattr(args, "func"):
        if hasattr(args, "log_level"):
            from omamer._utils import set_log_level, LOG

            set_log_level(args.log_level)

        if hasattr(args, "silent"):
            from omamer._utils import set_if_silent

            set_if_silent(args.silent)

        if not sys.warnoptions and not getattr(args, "log_level", "") == "debug":
            warnings.simplefilter("ignore", category=PerformanceWarning)
            warnings.simplefilter("ignore", category=RuntimeWarning)

        if hasattr(args, "nthreads"):
            # set number of threads before we call any other code
            import numba

            nthreads = args.nthreads if args.nthreads > 0 else get_thread_count()
            numba.set_num_threads(nthreads)

            os.environ["MKL_NUM_THREADS"] = os.environ[
                "NUMEXPR_NUM_THREADS"
            ] = os.environ["OMP_NUM_THREADS"] = str(nthreads)

        # call the relevant runner func
        args.func(args)
    else:
        parser.print_usage()

if __name__ == "__main__":
    main()