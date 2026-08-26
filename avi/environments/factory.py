"""Construction of the environments supported by the training entry point."""


def create_environment(config):
    """Build an environment from the normalized ``[env]`` configuration."""
    gamma = config["gamma"]
    env_name = config["name"].lower()

    if env_name == "c4":
        from avi.environments.c4 import Connect4

        return Connect4(gamma=gamma)

    if env_name == "hex":
        from avi.environments.hex import Hex

        return Hex(size=config["size"], gamma=gamma)

    if env_name == "othello":
        from avi.environments.othello import Othello

        return Othello(gamma=gamma)

    if env_name == "go9x9":
        from avi.environments.go import Go9x9

        return Go9x9(gamma=gamma)

    raise ValueError(f"Unknown environment: {env_name}")


__all__ = ["create_environment"]
