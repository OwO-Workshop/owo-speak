// Minimal audited macOS libxpc C bridge for OwO Speak (aarch64-apple-darwin, macOS 15+).
// Zero networking headers, zero sockets, zero malloc-backed xpc_shmem regions.

#include <dispatch/dispatch.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <xpc/xpc.h>

typedef void (*owo_xpc_event_fn)(xpc_connection_t peer, xpc_object_t event, void *ctx);
typedef void (*owo_xpc_peer_fn)(xpc_connection_t peer);

xpc_connection_t owo_xpc_connection_create_service(const char *service_name) {
    if (service_name == NULL) {
        return NULL;
    }
    return xpc_connection_create(service_name, NULL);
}

int owo_xpc_connection_set_peer_team_identity(
    xpc_connection_t connection,
    const char *signing_identifier
) {
    if (connection == NULL) {
        return -1;
    }
    return xpc_connection_set_peer_team_identity_requirement(connection, signing_identifier);
}

int owo_xpc_connection_set_peer_code_signing(
    xpc_connection_t connection,
    const char *requirement
) {
    if (connection == NULL || requirement == NULL) {
        return -1;
    }
    return xpc_connection_set_peer_code_signing_requirement(connection, requirement);
}

void owo_xpc_connection_set_event_handler_fn(
    xpc_connection_t connection,
    owo_xpc_event_fn callback,
    void *ctx
) {
    if (connection == NULL || callback == NULL) {
        return;
    }
    xpc_connection_set_event_handler(connection, ^(xpc_object_t event) {
        callback(connection, event, ctx);
    });
}

void owo_xpc_connection_activate(xpc_connection_t connection) {
    if (connection != NULL) {
        xpc_connection_activate(connection);
    }
}

void owo_xpc_connection_cancel(xpc_connection_t connection) {
    if (connection != NULL) {
        xpc_connection_cancel(connection);
    }
}

void owo_xpc_connection_send_message(xpc_connection_t connection, xpc_object_t message) {
    if (connection != NULL && message != NULL) {
        xpc_connection_send_message(connection, message);
    }
}

xpc_object_t owo_xpc_connection_send_message_with_reply_sync(
    xpc_connection_t connection,
    xpc_object_t message
) {
    if (connection == NULL || message == NULL) {
        return NULL;
    }
    return xpc_connection_send_message_with_reply_sync(connection, message);
}

xpc_object_t owo_xpc_shmem_create(void *region, size_t length) {
    if (region == NULL || length == 0) {
        return NULL;
    }
    return xpc_shmem_create(region, length);
}

size_t owo_xpc_shmem_map(xpc_object_t xshmem, void **out_region) {
    if (xshmem == NULL || out_region == NULL) {
        return 0;
    }
    *out_region = NULL;
    return xpc_shmem_map(xshmem, out_region);
}

xpc_object_t owo_xpc_dict_create(void) {
    return xpc_dictionary_create(NULL, NULL, 0);
}

xpc_object_t owo_xpc_dict_create_reply(xpc_object_t original) {
    if (original == NULL) {
        return NULL;
    }
    return xpc_dictionary_create_reply(original);
}

void owo_xpc_dict_set_bytes(
    xpc_object_t dict,
    const char *key,
    const void *bytes,
    size_t length
) {
    if (dict != NULL && key != NULL && bytes != NULL) {
        xpc_dictionary_set_data(dict, key, bytes, length);
    }
}

const void *owo_xpc_dict_get_bytes(
    xpc_object_t dict,
    const char *key,
    size_t *out_length
) {
    if (dict == NULL || key == NULL || out_length == NULL) {
        return NULL;
    }
    *out_length = 0;
    return xpc_dictionary_get_data(dict, key, out_length);
}

void owo_xpc_dict_set_value(xpc_object_t dict, const char *key, xpc_object_t value) {
    if (dict != NULL && key != NULL && value != NULL) {
        xpc_dictionary_set_value(dict, key, value);
    }
}

xpc_object_t owo_xpc_dict_get_value(xpc_object_t dict, const char *key) {
    if (dict == NULL || key == NULL) {
        return NULL;
    }
    return xpc_dictionary_get_value(dict, key);
}

bool owo_xpc_is_dictionary(xpc_object_t obj) {
    return obj != NULL && xpc_get_type(obj) == XPC_TYPE_DICTIONARY;
}

bool owo_xpc_is_error(xpc_object_t obj) {
    return obj != NULL && xpc_get_type(obj) == XPC_TYPE_ERROR;
}

void owo_xpc_release(xpc_object_t obj) {
    if (obj != NULL) {
        xpc_release(obj);
    }
}

void owo_xpc_main_run(owo_xpc_peer_fn peer_handler) {
    xpc_main(peer_handler);
}
