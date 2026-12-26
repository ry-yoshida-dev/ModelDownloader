class MirrorConflictError(Exception):
    """
    The repository chosen for a mirror already holds files of other weights, whose attribution a mirror would overwrite.
    """
