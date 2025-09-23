class Region:
    def __init__(self, label, x_min, x_max, y_min, y_max):
        self.label = label
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

    def is_point_in_region(self, x, y):
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def get_region_center(self):
        return (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2

    def get_region_size(self):
        return self.x_max - self.x_min, self.y_max - self.y_min

    def get_region_label(self):
        return self.label

    def __str__(self):
        return f"Region(label={self.label}, x_min={self.x_min}, x_max={self.x_max}, y_min={self.y_min}, y_max={self.y_max})"