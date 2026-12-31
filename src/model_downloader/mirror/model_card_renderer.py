from license_kit import LicenseDefinition, UseAssessment

from ..model_weights import ModelWeights
from .hugging_face_license_mapper import HuggingFaceLicenseMapper


class ModelCardRenderer:
    """
    Renders the ``README.md`` of a mirror repository: origin, files and digests, license, and obligations.
    """

    @staticmethod
    def render(weights: ModelWeights, assessment: UseAssessment, is_notice_included: bool) -> str:
        """
        Write the model card of a byte-identical mirror.

        Parameters
        ----------
        weights : ModelWeights
            Mirrored weights.
        assessment : UseAssessment
            Assessment of redistributing them under ``weights.license``, the weights license combined with the terms
            of their training datasets, whose licenses the card lists.
        is_notice_included : bool
            Whether a ``NOTICE`` file is uploaded with the weights.

        Returns
        -------
        str
            Markdown with Hugging Face metadata front matter.
        """
        licenses: list[LicenseDefinition] = sorted(assessment.licenses, key=lambda definition: definition.title)
        lines: list[str] = ["---", *HuggingFaceLicenseMapper.metadata(licenses), "---", "", f"# {weights.name}", ""]
        lines += [
            f"Unmodified mirror of model weights by {weights.origin.authors}, published at "
            + f"<{weights.origin.project_url}>.",
            "",
        ]
        if weights.origin.paper_url is not None:
            lines += [f"Paper: <{weights.origin.paper_url}>", ""]
        lines += ["## Files", "", "| File | sha256 | Original sources |", "| --- | --- | --- |"]
        for remote_file in weights.remote_files:
            sources: str = "<br>".join(f"<{source.description}>" for source in remote_file.sources)
            lines.append(f"| `{remote_file.filename}` | `{remote_file.sha256}` | {sources} |")
        lines += ["", f"The weights are in the {weights.weight_format.value} format.", ""]
        if weights.training_datasets:
            titles: str = ", ".join(dataset.definition.short_title for dataset in weights.training_datasets)
            lines += [f"The weights were trained on datasets whose terms are part of the license below: {titles}.", ""]
        lines += ["## License", ""]
        lines += [
            f"- {definition.title}" + (f": <{definition.url}>" if definition.url is not None else "")
            for definition in licenses
        ]
        included: str = "`LICENSE` and `NOTICE`" if is_notice_included else "`LICENSE`"
        lines += ["", f"The license text is included as {included}, and remains authoritative."]
        obligations: list[str] = sorted({requirement.obligation.value for requirement in assessment.requirements})
        if obligations:
            lines += [
                "Redistributing these files brings these obligations into effect: " + ", ".join(obligations) + "."
            ]
        lines += ["The files are not modified.", ""]
        return "\n".join(lines)
