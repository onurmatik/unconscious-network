"""
URL configuration for unconscious project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.conf import settings
from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import include, path

from maps.api import api
from users import auth as user_auth
from users import views as user_views

urlpatterns = [
    path('', include('unconscious.mcp_oauth.urls')),
    path(settings.ADMIN_URL, admin.site.urls),
    path('api/', api.urls),
    path('accounts/login/', user_auth.login_view, name='login'),
    path('accounts/logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('accounts/', include('users.urls')),
    path('pro/', user_views.pro, name='pro'),
    path('', include('maps.urls')),
]
