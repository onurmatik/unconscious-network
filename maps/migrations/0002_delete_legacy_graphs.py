from django.db import migrations


def delete_legacy_graphs(apps, schema_editor):
    ConceptMap = apps.get_model("maps", "ConceptMap")
    ConceptMap.objects.all().delete()


class Migration(migrations.Migration):
    dependencies = [
        ("maps", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(delete_legacy_graphs, migrations.RunPython.noop),
    ]
