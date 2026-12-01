# Milestone 2: Formula 1 Knowledge Graph (Neo4j)

## Files

- `Create_kg.py`: builds the graph from the CSVs in this folder. Every node and relationship is MERGEd on
  its unique id, so re-running it does not create duplicates.
- `queries.txt`: the five verification queries.
- `check_kg.py`: helper that runs the queries and some property-type checks and writes `check_output.txt`.
- `check_output.txt`: its output on the loaded graph (also used as mock retrieval rows in Milestone 3).
- `config.example.txt`: template for the Neo4j credentials.
- `*.csv`: the nine source tables.

## Run

1. Start the database in Neo4j Desktop.
2. Copy `config.example.txt` to `config.txt` and set your password (`config.txt` is not committed).
3. `pip install neo4j`
4. `python Create_kg.py` (expected: 51,113 nodes and 163,510 relationships)
5. `python check_kg.py` to run the verification queries.

## Schema

Nodes: `Driver`, `Constructor`, `Circuit`, `Season`, `Status`, `Race`, `Result`, `Qualifying`, `PitStop`.

Relationships:
`(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`,
`(Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)`, `(Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)`,
`(Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)`, `(Result)-[:HAS_STATUS]->(Status)`.
