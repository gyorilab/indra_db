# INDRA DB

<img align="left" src="https://s3.amazonaws.com/bigmech/indra-db/indra_db_logo.png" width="480" height="200" />

The INDRA (Integrated Network and Dynamical Reasoning Assembler) Database is a
framework for creating, maintaining, and accessing a database of content,
readings, and statements. This implementation is currently designed to work
with Amazon Web Services RDS running Postgres. Used as a backend to INDRA, 
the INDRA Database provides a systematic way of scaling the knowledge
acquired from other databases, reading, and manual input. The database is 
accessible through a Python client and a REST api.

## REST API

The INDRA DB is available via a web UI at: https://db.indra.bio

At the same URL, a REST service is also available which allows for programmatic usage
as documented here: https://gyorilab.github.io/indra_db/rest_api_doc/index.html

A Swagger UI documentation of the REST API is available at:
https://db.indra.bio/api-docs

A convenient way to query the INDRA DB is via INDRA's built-in client towards INDRA DB
which is documented here: https://indra.readthedocs.io/en/latest/modules/sources/indra_db_rest/index.html.

## Knowledge sources

The INDRA Database currently integrates and distills knowledge from several
different sources, both biology-focused natural language processing systems and
other pre-existing databases.

For an up-to-date summary of the content in the INDRA Database, see the summary 
page at https://db.indra.bio/summary.

### Daily Readers
We have read all available content, and every day we run the following readers:
- [REACH](https://github.com/clulab/reach)
- [Sparser](https://github.com/ddmcdonald/sparser)

we read all new content with the following readers:
- [Eidos](https://github.com/clulab/eidos)
- [ISI](https://github.com/sgarg87/big_mech_isi_gg)
- MTI (webservice no longer available,
  [archived page about the tool](https://wayback.archive-it.org/7867/20241213191923/https://lhncbc.nlm.nih.gov/ii/tools/MTI.html)) -
  used specifically to tag content with topic terms.

we read a limited subset of new content with the following reader:
- [TRIPS](https://trips.ihmc.us/parser/)

on the latest content drawn from:
- [PubMed](https://www.ncbi.nlm.nih.gov/pubmed/)
- [PubMed Central](https://pmc.ncbi.nlm.nih.gov/)
- [Elsevier](https://www.elsevier.com/) (requires special access)

### Other Readers
We also include more or less static content extracted from the following readers:
- [RLIMS-P](https://research.bioinformatics.udel.edu/itextmine/integrate)

### Other Databases
We include the information from these pre-existing databases:
- [Pathway Commons database](https://pathwaycommons.org/)
- [BEL Large Corpus](https://github.com/OpenBEL/)
- [SIGNOR](https://signor.uniroma2.it/)
- [BioGRID](https://thebiogrid.org/)
- [TAS](https://labsyspharm.shinyapps.io/smallmoleculesuite/)
- [TRRUST](https://www.grnpedia.org/trrust/)
- [PhosphoSitePlus](https://www.phosphosite.org/)
- [Causal Biological Networks Database](https://github.com/pybel/cbn-bel) (bel export)
- _VirHostNet_ (retired) - [paper link](https://doi.org/10.1093/nar/gkn794)
- [CTD](http://ctdbase.org/)
- _Phospho.ELM_ (retired) - [paper link](https://doi.org/10.1093/nar/gkq1104)
- [DrugBank](https://go.drugbank.com/)
- [CONIB](https://pharmacome.github.io/conib/)
- [CRoG](https://github.com/chemical-roles/chemical-roles)
- [DGI](https://www.dgidb.org/)

These databases are retrieved primarily using the tools in `indra.sources`. The
statements extracted from all of these sources are stored and updated in the
database.

## Knowledge Assembly

The INDRA Database uses the powerful internal assembly tools available in INDRA
but implemented for large-scale incremental assembly. The resulting corpus of
cleaned and de-duplicated statements, each with fully maintained provenance, is
the primary product of the database.

For more details on the internal assembly process of INDRA, see the
[INDRA documentation](http://indra.readthedocs.io/en/latest/modules/preassembler).

## Access

The content in the database can be accessed by those that created it using the
`indra_db.client` submodule. This repo also implements a REST API which can be
used by those without direct acccess to the database. For access to our REST
API, please contact the authors.

## Installation

The INDRA database only works for Python 3.6+, though some parts are still compatible with 3.5.

First, [install INDRA](http://indra.readthedocs.io/en/latest/installation.html),
then simply clone this repo, and make sure that it is visible in your
`PYTHONPATH`.

## Funding
The development of INDRA DB is funded under the DARPA Communicating with Computers program (ARO grant W911NF-15-1-0544).
