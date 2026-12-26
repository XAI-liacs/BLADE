# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))


# -- Project information -----------------------------------------------------

project = 'BLADE'
copyright = '2025, Niki van Stein'
author = 'Niki van Stein'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinxext.opengraph",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Google-style docstrings (Args:, Returns:, Raises:)
    "myst_parser",
    "nbsphinx",
    "sphinx_copybutton",
    "sphinx_multiversion",
    "sphinx_design",
]

nbsphinx_allow_errors = True  # Continue through errors in notebook cells
# The notebooks need an LLM; show them as saved instead of running them.
nbsphinx_execute = "never"
# "Attributes:" sections as fields of the class, so that an attribute that
# is also annotated on the class is not documented twice.
napoleon_use_ivar = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "presentation",  # talk slides and their build scripts
    "dev-plans",  # design notes, not user documentation
    "media/**/*.md",  # attribution notes next to the figure sources
    "notebooks/getting_started.ipynb",  # superseded by the other notebooks
    "notebooks/results",
]

autodoc_mock_imports = ["modcma"]

# sphinx-multiversion configuration
# Only releases from v1.2.0 on: older tags no longer build cleanly (their
# API pages need packages that are no longer installed).
smv_tag_whitelist = r"^v(1\.([2-9]|[1-9]\d+)|([2-9]|[1-9]\d+)\.\d+)\.\d+$"
smv_branch_whitelist = r"^main$"
smv_released_pattern = r"^refs/tags/v\d+\.\d+\.\d+$"
smv_outputdir_format = "{ref.name}"

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "furo"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# Files copied as-is to the root of the built site. experiment.schema.json is
# the JSON schema of YAML experiments, for editor completion:
# https://xai-liacs.github.io/BLADE/experiment.schema.json
html_extra_path = ['_extra']

html_title = "BLADE"
html_favicon = "_static/blade-mark.png"
html_css_files = ["css/blade.css"]

# Brand colours of the banner (docs/media/banner): violet for links and
# accents, pink as a second accent.
html_theme_options = {
    "light_logo": "blade-mark.png",
    "dark_logo": "blade-mark-dark.png",
    "source_repository": "https://github.com/XAI-liacs/BLADE",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#6a4cf0",
        "color-brand-content": "#6a4cf0",
        "color-admonition-title-background--note": "#efeaff",
    },
    "dark_css_variables": {
        "color-brand-primary": "#b8a9ff",
        "color-brand-content": "#b8a9ff",
        "color-background-primary": "#0f1117",
        "color-background-secondary": "#151821",
    },
}

# Link previews (social media, chat): the banner as preview image.
ogp_site_url = "https://xai-liacs.github.io/BLADE/"
ogp_image = "https://xai-liacs.github.io/BLADE/_static/blade-social-preview.png"
ogp_description_length = 200
