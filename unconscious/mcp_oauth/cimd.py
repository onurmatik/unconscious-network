from __future__ import annotations

from oauth2_provider.cimd import CIMDError, SafeMetadataFetcher


class PublicClientMetadataFetcher(SafeMetadataFetcher):
    """Accept ChatGPT's transitional CIMD document only when public auth is offered."""

    def fetch(self, client_id):
        metadata, max_age = super().fetch(client_id)
        methods = metadata.get('token_endpoint_auth_methods_supported')
        if methods is not None:
            if not isinstance(methods, list) or not all(isinstance(item, str) for item in methods):
                raise CIMDError('token_endpoint_auth_methods_supported must be an array of strings')
            if 'none' not in methods:
                raise CIMDError('CIMD client does not offer public token endpoint authentication')
            metadata = dict(metadata)
            # DOT 3.4 reads the legacy singular field. Select the safe intersection.
            metadata['token_endpoint_auth_method'] = 'none'
        elif metadata.get('token_endpoint_auth_method', 'none') != 'none':
            raise CIMDError('CIMD client must support token_endpoint_auth_method none')
        return metadata, max_age

