from maps.entitlements import entitlement_snapshot


def billing_state(request):
    return {"billing": entitlement_snapshot(request.user)}
