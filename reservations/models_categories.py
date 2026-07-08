from django.db import models

class Category(models.Model):
    """
    Represents a zone or room in the restaurant (e.g., VIP, Terrace, Main Hall).
    """
    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)

    class Meta:
        verbose_name_plural = "Categories"

    def __str__(self):
        return self.name
