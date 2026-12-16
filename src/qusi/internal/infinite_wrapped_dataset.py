import itertools
import random
from typing import Iterator, Self, TypeVar

from torch.utils.data import Dataset, IterableDataset

_T_co = TypeVar("_T_co", covariant=True)


class InfiniteWrappedDataset(IterableDataset[_T_co]):
    @classmethod
    def new(cls, dataset_to_wrap: Dataset) -> Self:
        return cls(inner_dataset=dataset_to_wrap)

    def __init__(self, inner_dataset):
        super().__init__()
        self.inner_dataset = inner_dataset
        self.rng = random.Random()

    def __iter__(self) -> Iterator[_T_co]:
        for epoch in itertools.count():
            # If it's an infinite dataset, we don't need to shuffle because it will never run out.
            # If it's an iterable dataset, we should assume we can't shuffle.
            # Only in the indexable dataset case do we shuffle.
            # Workers and ranks should have their appropriate indexing mapping already.
            if isinstance(self.inner_dataset, IterableDataset):
                observations = iter(self.inner_dataset)
            else:
                indices = list(range(len(self.inner_dataset)))
                if epoch > 0:
                    self.rng.seed(epoch)
                    self.rng.shuffle(indices)
                observations = (self.inner_dataset[index] for index in indices)
            try:
                observation0 = next(observations)
            except StopIteration:
                raise ValueError('Tried infinitely iterating on an empty dataset shard.') from None
            yield observation0
            yield from observations
