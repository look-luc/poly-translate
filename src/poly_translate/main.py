from src.model.model import System


def main(train:bool=True):
    if train:
        system = System()

        system.train()
