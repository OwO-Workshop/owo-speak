//! Narrow `ByteStreamSource` seam (`PROG-038`/`PROG-043`) and strict TLS 1.3-only
//! `rustls` HTTPS transport (`ureq` with bespoke `Tls13Connector`).

use std::fmt;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::time::Duration;

use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use rustls_pki_types::ServerName;
use ureq::Agent;
use ureq::unversioned::resolver::DefaultResolver;
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, TcpConnector, Transport,
    TransportAdapter,
};

use crate::error::{FetchError, FetchResult};
use crate::policy;

/// TCP + TLS connection setup timeout in seconds.
const CONNECT_TIMEOUT_SECS: u64 = 30;
/// HTTP response header timeout in seconds.
const RESPONSE_HEADER_TIMEOUT_SECS: u64 = 60;
/// Ephemeral CLI User-Agent string (zero host/user fingerprinting).
const USER_AGENT: &str = "owo-fetch/0.1.0";

/// Single HTTP response returned by a [`ByteStreamSource`].
pub struct StreamResponse {
    /// Numeric HTTP status code (e.g. 200, 302).
    pub status: u16,
    /// Optional `Location` header for 3xx redirects.
    pub location: Option<String>,
    /// Optional `Content-Length` header value if valid `u64`.
    pub content_length: Option<u64>,
    /// Streaming response body reader.
    pub body: Box<dyn Read + Send>,
}

/// Transport seam for HTTPS model downloads.
///
/// Production code uses [`RustlsTls13Transport`]; offline tests inject a deterministic mock
/// implementing this trait so `cargo test` performs zero live network access.
pub trait ByteStreamSource {
    /// Executes a single HTTP GET request for `url` without automatically following redirects.
    fn get(&self, url: &str) -> FetchResult<StreamResponse>;
}

/// Opens a verified HTTPS download stream, enforcing HTTPS-only + allowlisted hosts on the
/// initial URL and every redirect hop up to [`policy::MAX_REDIRECTS`].
pub fn open_verified_download_stream(
    source: &dyn ByteStreamSource,
    initial_url: &str,
) -> FetchResult<Box<dyn Read + Send>> {
    let mut current_url = policy::validate_download_url(initial_url)?
        .as_str()
        .to_owned();
    let mut redirects_followed = 0_usize;

    loop {
        let response = source.get(&current_url)?;
        match response.status {
            200 => return Ok(response.body),
            301 | 302 | 303 | 307 | 308 => {
                if redirects_followed >= policy::MAX_REDIRECTS {
                    return Err(FetchError::TooManyRedirects {
                        max_redirects: policy::MAX_REDIRECTS,
                    });
                }
                let Some(location) = response.location.as_deref() else {
                    return Err(FetchError::DisallowedUrl {
                        url: current_url,
                        reason: format!(
                            "HTTP {} redirect missing Location header",
                            response.status
                        ),
                    });
                };
                let next_url = policy::resolve_redirect_url(&current_url, location)?;
                current_url = next_url.as_str().to_owned();
                redirects_followed += 1;
            }
            other => {
                return Err(FetchError::HttpStatus {
                    url: current_url,
                    status: other,
                });
            }
        }
    }
}

/// Production HTTPS downloader backed by `ureq` and a strict TLS 1.3-only `rustls` connector
/// (`ring` crypto provider + `webpki-roots`, zero `openssl-sys`, zero plain HTTP).
pub struct RustlsTls13Transport {
    agent: Agent,
}

impl RustlsTls13Transport {
    /// Builds a new strict TLS 1.3-only HTTPS transport.
    pub fn new() -> FetchResult<Self> {
        let tls_config = build_tls13_client_config()?;
        let connector = ().chain(TcpConnector::default()).chain(Tls13Connector {
            config: Arc::new(tls_config),
        });

        let agent_config = Agent::config_builder()
            .https_only(true)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
            .timeout_recv_response(Some(Duration::from_secs(RESPONSE_HEADER_TIMEOUT_SECS)))
            .user_agent(USER_AGENT)
            .build();

        let agent = Agent::with_parts(agent_config, connector, DefaultResolver::default());
        Ok(Self { agent })
    }
}

impl ByteStreamSource for RustlsTls13Transport {
    fn get(&self, url: &str) -> FetchResult<StreamResponse> {
        let validated = policy::validate_download_url(url)?;
        let response =
            self.agent
                .get(validated.as_str())
                .call()
                .map_err(|err| FetchError::Transport {
                    url: validated.as_str().to_owned(),
                    message: err.to_string(),
                })?;

        let status = response.status().as_u16();
        let location = response
            .headers()
            .get("location")
            .and_then(|val| val.to_str().ok())
            .map(str::to_owned);
        let content_length = response
            .headers()
            .get("content-length")
            .and_then(|val| val.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());
        let body: Box<dyn Read + Send> = Box::new(response.into_body().into_reader());

        Ok(StreamResponse {
            status,
            location,
            content_length,
            body,
        })
    }
}

/// Builds a `rustls::ClientConfig` pinned exclusively to TLS 1.3 with `ring` and `webpki-roots`.
pub(crate) fn build_tls13_client_config() -> FetchResult<ClientConfig> {
    // `ring` is pinned intentionally to avoid heavy CMake/C dependencies (`aws-lc-rs`) in the
    // minimal ephemeral fetcher; `rustls 0.23.48` deprecates `ring::default_provider` only for
    // lack of post-quantum key exchange, while all downloaded bytes remain pinned by SHA-256.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let root_store = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| FetchError::Transport {
            url: "<tls-init>".to_owned(),
            message: format!("failed to configure TLS 1.3-only rustls client: {err}"),
        })?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    config.enable_sni = true;
    Ok(config)
}

/// Bespoke `ureq` transport connector enforcing TLS 1.3 ONLY on every outbound socket.
struct Tls13Connector {
    config: Arc<ClientConfig>,
}

impl fmt::Debug for Tls13Connector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tls13Connector").finish()
    }
}

impl<In: Transport> Connector<In> for Tls13Connector {
    type Out = RustlsTls13Stream;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        // Defense in depth: unconditionally refuse non-HTTPS requests at the connector layer.
        if !details.needs_tls() {
            return Err(ureq::Error::Tls(
                "plain HTTP is banned; TLS 1.3 HTTPS is required",
            ));
        }

        let Some(transport) = chained else {
            return Err(ureq::Error::Tls("missing underlying TCP transport"));
        };

        let Some(authority) = details.uri.authority() else {
            return Err(ureq::Error::Tls("missing URI authority for TLS SNI"));
        };
        let host = authority
            .host()
            .trim_start_matches('[')
            .trim_end_matches(']');
        let server_name = ServerName::try_from(host.to_owned())
            .map_err(|_| ureq::Error::Tls("invalid DNS server name for TLS 1.3 SNI"))?;

        let mut conn = ClientConnection::new(Arc::clone(&self.config), server_name)
            .map_err(|err| ureq::Error::Io(io::Error::other(err)))?;
        let mut sock = TransportAdapter::new(transport.boxed(), details.current_time.clone());
        sock.set_timeout(details.timeout);
        conn.complete_io(&mut sock).map_err(ureq::Error::Io)?;

        let buffers = LazyBuffers::new(
            details.config.input_buffer_size(),
            details.config.output_buffer_size(),
        );
        let stream = StreamOwned { conn, sock };

        Ok(Some(RustlsTls13Stream { buffers, stream }))
    }
}

/// Active TLS 1.3-encrypted `ureq` transport stream.
struct RustlsTls13Stream {
    buffers: LazyBuffers,
    stream: StreamOwned<ClientConnection, TransportAdapter>,
}

impl fmt::Debug for RustlsTls13Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RustlsTls13Stream").finish()
    }
}

impl Transport for RustlsTls13Stream {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let output = &self.buffers.output()[..amount];
        self.stream.write_all(output).map_err(ureq::Error::Io)?;
        Ok(())
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let input = self.buffers.input_append_buf();
        let amount = self.stream.read(input).map_err(ureq::Error::Io)?;
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    fn is_open(&mut self) -> bool {
        self.stream.get_mut().get_mut().is_open()
    }

    fn is_tls(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Cursor;

    struct MapTransport {
        responses: HashMap<String, (u16, Option<String>, Vec<u8>)>,
    }

    impl ByteStreamSource for MapTransport {
        fn get(&self, url: &str) -> FetchResult<StreamResponse> {
            let Some((status, location, bytes)) = self.responses.get(url) else {
                return Err(FetchError::HttpStatus {
                    url: url.to_owned(),
                    status: 404,
                });
            };
            Ok(StreamResponse {
                status: *status,
                location: location.clone(),
                content_length: Some(bytes.len() as u64),
                body: Box::new(Cursor::new(bytes.clone())),
            })
        }
    }

    #[test]
    fn tls13_client_config_constructs_cleanly() -> FetchResult<()> {
        let _config = build_tls13_client_config()?;
        let _transport = RustlsTls13Transport::new()?;
        Ok(())
    }

    #[test]
    fn redirect_loop_follows_allowlisted_https_and_rejects_downgrade_or_unlisted() -> FetchResult<()>
    {
        let mut responses = HashMap::new();
        responses.insert(
            "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/model.gguf".to_owned(),
            (
                302,
                Some("https://objects.githubusercontent.com/asset/model.gguf".to_owned()),
                Vec::new(),
            ),
        );
        responses.insert(
            "https://objects.githubusercontent.com/asset/model.gguf".to_owned(),
            (200, None, b"verified-bytes".to_vec()),
        );
        responses.insert(
            "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/evil-redir.gguf"
                .to_owned(),
            (
                302,
                Some("https://evil.example.com/model.gguf".to_owned()),
                Vec::new(),
            ),
        );
        responses.insert(
            "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/http-redir.gguf"
                .to_owned(),
            (
                302,
                Some("http://objects.githubusercontent.com/asset/model.gguf".to_owned()),
                Vec::new(),
            ),
        );

        let transport = MapTransport { responses };

        let mut reader = open_verified_download_stream(
            &transport,
            "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/model.gguf",
        )?;
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|source| FetchError::Io {
                context: "read mocked stream",
                source,
            })?;
        assert_eq!(buf, b"verified-bytes");

        assert!(matches!(
            open_verified_download_stream(
                &transport,
                "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/evil-redir.gguf"
            ),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            open_verified_download_stream(
                &transport,
                "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/http-redir.gguf"
            ),
            Err(FetchError::DisallowedUrl { .. })
        ));
        Ok(())
    }

    #[test]
    fn redirect_loop_enforces_max_redirects() {
        let mut responses = HashMap::new();
        for hop in 0..=policy::MAX_REDIRECTS {
            let cur = format!("https://huggingface.co/hop/{hop}/model.gguf");
            let next = format!("https://huggingface.co/hop/{}/model.gguf", hop + 1);
            responses.insert(cur, (302, Some(next), Vec::new()));
        }
        let transport = MapTransport { responses };
        assert!(matches!(
            open_verified_download_stream(&transport, "https://huggingface.co/hop/0/model.gguf"),
            Err(FetchError::TooManyRedirects { .. })
        ));
    }
}
