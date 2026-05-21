from django.contrib.auth import login
from django.shortcuts import redirect, render

from .forms import SignUpForm


def signup(request):
    if request.user.is_authenticated:
        return redirect("maps:index")

    if request.method == "POST":
        form = SignUpForm(request.POST)
        if form.is_valid():
            user = form.save(commit=False)
            user.email = form.cleaned_data.get("email", "")
            user.save()
            profile = user.profile
            profile.display_name = form.cleaned_data.get("display_name", "")
            profile.save(update_fields=["display_name", "updated_at"])
            login(request, user)
            return redirect("maps:new")
    else:
        form = SignUpForm()

    return render(request, "users/signup.html", {"form": form})
