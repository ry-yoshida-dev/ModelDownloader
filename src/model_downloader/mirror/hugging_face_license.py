from typing import ClassVar

from license_kit import LicenseDefinition


class HuggingFaceLicense:
    """
    Maps SPDX identifiers to the license identifiers of Hugging Face model card metadata.
    """

    IDENTIFIERS: ClassVar[dict[str, str]] = {
        "Apache-2.0": "apache-2.0",
        "MIT": "mit",
        "BSD-2-Clause": "bsd-2-clause",
        "BSD-3-Clause": "bsd-3-clause",
        "CC0-1.0": "cc0-1.0",
        "CC-BY-4.0": "cc-by-4.0",
        "CC-BY-SA-3.0": "cc-by-sa-3.0",
        "CC-BY-SA-4.0": "cc-by-sa-4.0",
        "CC-BY-ND-4.0": "cc-by-nd-4.0",
        "CC-BY-NC-4.0": "cc-by-nc-4.0",
        "CC-BY-NC-SA-4.0": "cc-by-nc-sa-4.0",
        "CC-BY-NC-ND-4.0": "cc-by-nc-nd-4.0",
        "MPL-2.0": "mpl-2.0",
        "LGPL-2.1-only": "lgpl-2.1",
        "LGPL-2.1-or-later": "lgpl-2.1",
        "LGPL-3.0-only": "lgpl-3.0",
        "LGPL-3.0-or-later": "lgpl-3.0",
        "GPL-2.0-only": "gpl-2.0",
        "GPL-2.0-or-later": "gpl-2.0",
        "GPL-3.0-only": "gpl-3.0",
        "GPL-3.0-or-later": "gpl-3.0",
        "AGPL-3.0-only": "agpl-3.0",
        "AGPL-3.0-or-later": "agpl-3.0",
        "ODbL-1.0": "odbl",
    }

    @classmethod
    def metadata(cls, licenses: list[LicenseDefinition]) -> list[str]:
        """
        Front matter lines declaring the licenses of a model card.

        Parameters
        ----------
        licenses : list[LicenseDefinition]
            Licenses applying to the weights.

        Returns
        -------
        list[str]
            ``license: <id>`` for one license the Hub knows, otherwise ``license: other`` with ``license_name`` and,
            for a single license with a URL, ``license_link``.
        """
        if len(licenses) == 1 and licenses[0].identifier in cls.IDENTIFIERS:
            return [f"license: {cls.IDENTIFIERS[licenses[0].identifier]}"]
        names: str = " AND ".join(definition.short_title for definition in licenses)
        lines: list[str] = ["license: other", f"license_name: {names}"]
        links: list[str] = [definition.url for definition in licenses if definition.url is not None]
        return lines + ([f"license_link: {links[0]}"] if len(licenses) == 1 and links else [])
