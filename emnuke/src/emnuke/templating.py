"""Génération de fichiers d'entrée à partir de templates Jinja.

Un « jeu de templates » est un dossier contenant des fichiers `*.xml.j2`,
`*.x2m.j2`, etc. Chacun est rendu avec le même contexte et écrit sans son
extension `.j2`. Le mécanisme est indépendant du code de calcul : OpenMC
(XML) aujourd'hui, DRAGON ou OpenMOC demain, avec d'autres templates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from jinja2 import Environment, FileSystemLoader, StrictUndefined


def make_environment(template_dir: Path) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(template_dir)),
        undefined=StrictUndefined,  # une variable manquante est une erreur
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        autoescape=False,
    )


def render_directory(
    template_dir: Path, context: Mapping[str, Any], out_dir: Path
) -> list[Path]:
    """Rend tous les `*.j2` de `template_dir` dans `out_dir`."""
    template_dir = Path(template_dir)
    templates = sorted(template_dir.glob("*.j2"))
    if not templates:
        raise FileNotFoundError(f"Aucun template *.j2 dans {template_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_environment(template_dir)
    written: list[Path] = []
    for tpl in templates:
        target = out_dir / tpl.name.removesuffix(".j2")
        target.write_text(env.get_template(tpl.name).render(**context), encoding="utf-8")
        written.append(target)
    return written
