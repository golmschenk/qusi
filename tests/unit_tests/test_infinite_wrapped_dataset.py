from itertools import islice

from torch.utils.data import IterableDataset

from qusi.internal.infinite_wrapped_dataset import InfiniteWrappedDataset


def test_infinite_wrapped_dataset_repeats_finite_iterable():
    class FiniteDataset(IterableDataset[int]):
        def __iter__(self):
            return iter([1, 2, 3])

    dataset = InfiniteWrappedDataset(FiniteDataset())

    first_eight_observations = list(islice(dataset, 8))

    # Second half expected to be shuffled with a RNG seeded to the epoch number.
    assert first_eight_observations == [1, 2, 3, 1, 2, 3, 1, 2]
