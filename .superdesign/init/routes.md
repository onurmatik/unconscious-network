# Routes

## Django URL Map

- `/` -> `maps.views.index` -> `templates/maps/index.html`
- `/methodology/` -> `maps.views.methodology` -> `templates/maps/methodology.html`
- `/maps/new/` -> `maps.views.new_map` -> `templates/maps/new.html`
- `/maps/<uuid:public_id>/` -> `maps.views.detail` -> `templates/maps/detail.html`
- `/maps/<uuid:public_id>/versions/<int:version_number>/` -> `maps.views.version_detail` -> `templates/maps/detail.html`
- `/accounts/login/` -> Django `LoginView` -> `templates/registration/login.html`
- `/accounts/signup/` -> `users.views.signup` -> `templates/users/signup.html`
- `/accounts/logout/` -> Django `LogoutView`

## Landing Target

The primary landing page is `/`, rendered by `templates/maps/index.html`.
