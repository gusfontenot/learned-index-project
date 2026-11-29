import csv
from pathlib import Path
import osmium


class LongitudeExtractor(osmium.SimpleHandler):
    def __init__(self, writer):
        super().__init__()
        self.writer = writer
        self.count = 0

    def node(self, node):
        if node.location.valid():
            self.writer.writerow([node.location.lon])
            self.count += 1


input_path = Path("data/osm/monaco-261127.osm.pbf")
output_path = Path("data/osm/monaco_longitudes.csv")

with output_path.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["longitude"])

    handler = LongitudeExtractor(writer)
    handler.apply_file(str(input_path))

print(f"Extracted {handler.count:,} longitude coordinates.")
print(f"Saved to {output_path}")