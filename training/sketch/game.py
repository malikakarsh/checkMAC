"""The guessing game: what the student sees, and the right answers."""


def make_round(numbers):
    """Split one cat's list into what the student sees and what it must guess."""
    sees = numbers[:-1]    # everything except the last number
    answers = numbers[1:]          # everything except the first number
    return sees, answers


if __name__ == "__main__":
    sees, answers = make_round([91, 91, 40, 7, 91])
    print("sees:   ", sees)
    print("answers:", answers)
    print("CORRECT!" if answers == [91, 40, 7, 91] else "Not yet. It should be [91, 40, 7, 91]")
