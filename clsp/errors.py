class CLSPError(Exception):
    """
    Exception raised by CLSP for invalid inputs and failed estimates.

    A CLSPError is raised for malformed, inconsistent or non-finite inputs
    and for a failed pseudoinverse estimate. An optional error code is
    appended to the message: " [Code: …]" by str(), " (Code: …)" in the
    exception arguments; as_dict() returns {"error": …, "code": …}.

    Parameters
    ----------
    message : str, optional
        Description of the error. Defaults to a generic CLSP message.

    code : int or str, optional
        Error code or identifier for downstream handling.

    Usage
    -----
    raise CLSPError("Matrix A and b are incompatible", code=101)
    """
    def __init__(
        self,
        message: str = "An error occurred in CLSP",
        code: int | str | None = None,
    ):
        self.message = message
        self.code    = code
        full_message = (f"{message} (Code: {code})" if code is not None
                        else message)
        super().__init__(full_message)

    def __str__(self) -> str:
        return (self.message if self.code is None
                else f"{self.message} [Code: {self.code}]")

    def as_dict(self) -> dict:
        return {"error": self.message, "code": self.code}
