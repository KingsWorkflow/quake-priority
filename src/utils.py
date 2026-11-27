

logger = logging.getLogger("kilo")


def set_seed(seed):
    """Set random seed for numpy."""
    import numpy as np
    np.random.seed(seed)
    logger.info(f"set_seed({seed})")


def get_logger(name):
    return logging.getLogger(name)
