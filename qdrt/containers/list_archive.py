class ListArchive:
    def __init__(self):
        self.data = {}

    def add(self, solution, objective, measures, **fields):
        self.data = {
            'solution': solution,
            'objective': objective,
            'measures': measures,
            **fields,
        }

    def sample_elites(self, n: int):
        return self.data

    @property
    def stats(self):
        return None
