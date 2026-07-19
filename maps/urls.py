from django.urls import path

from . import views

app_name = "maps"

urlpatterns = [
    path("", views.index, name="index"),
    path("methodology/", views.methodology, name="methodology"),
    path("maps/mine/", views.my_maps, name="my_maps"),
    path("maps/new/", views.new_map, name="new"),
    path("maps/<uuid:public_id>/", views.detail, name="detail"),
    path("maps/<uuid:public_id>/draft/", views.update_draft, name="update_draft"),
    path("maps/<uuid:public_id>/publish/", views.publish, name="publish"),
    path(
        "maps/<uuid:public_id>/versions/<int:version_number>/",
        views.version_detail,
        name="version",
    ),
    path(
        "maps/<uuid:public_id>/versions/<int:version_number>/social-card.png",
        views.social_image,
        name="social_image",
    ),
    path(
        "maps/<uuid:public_id>/versions/<int:version_number>/fork/",
        views.fork,
        name="fork",
    ),
]
