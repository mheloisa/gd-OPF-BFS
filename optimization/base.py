from abc import ABC, abstractmethod

class MetaheuristicBase(ABC):
    @abstractmethod
    def optimize(self):
        pass