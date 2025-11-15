from typing import Optional

class EarlyStopping:
    """
    Early stopping utility for PyTorch training.

    Stops training if validation loss does not improve after a given patience.

    Parameters
    ----------
    patience : int
        Number of epochs to wait after last improvement before stopping.
    min_delta : float
        Minimum decrease in loss to count as an improvement (prevents small fluctuations from resetting patience).

    Example
    -------
    >>> es = EarlyStopping(patience=5, min_delta=1e-4)
    >>> for epoch in range(epochs):
    >>>     ...
    >>>     if es.step(val_loss, model):
    >>>         print("Early stopping triggered!")
    >>>         break
    >>> es.restore_best(model)
    """
    def __init__(self, patience: int = 3, min_delta: float = 0.0) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.best_loss: float = float('inf')
        self.best_state: Optional[dict] = None
        self.counter: int = 0

    def step(self, loss: float, model) -> bool:
        """
        Update state with new loss, and return True if training should stop.

        Parameters
        ----------
        loss : float
            Current epoch's loss (should be validation loss if possible).
        model : nn.Module
            PyTorch model being trained.

        Returns
        -------
        stop : bool
            Whether training should be stopped (patience exhausted).
        """
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            # Always move weights to CPU to avoid GPU memory leak
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

    def restore_best(self, model) -> None:
        """
        Restore model parameters to the best observed state.
        """
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
