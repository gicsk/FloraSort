"""Scientific names: folder/checklist parsing, WCVP (bundled), GBIF and iNaturalist lookups, and
the NameResolver every other module uses."""
from .parse import BINOMIAL, CJK, FAMILY_DIR, NOT_EPITHETS, is_family_dir, parse_genus, parse_name

__all__ = ["BINOMIAL", "CJK", "FAMILY_DIR", "NOT_EPITHETS", "is_family_dir", "parse_genus", "parse_name"]
