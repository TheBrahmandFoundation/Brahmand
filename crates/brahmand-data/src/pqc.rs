//! Pure-Rust NSA CNSA 2.0 Post-Quantum Cryptography (`brahmand-data::pqc`, `#![forbid(unsafe_code)]`).
//!
//! Implements byte-for-byte wire-compatible cryptography across the Innvt ecosystem (`.NET 10`
//! `Innvt.Framework.Contracts.Crypto` ↔ Pure Rust) using SnV-audited zero-vulnerability crates:
//! - **FIPS 203 `ML-KEM-1024`** (`fips203 0.5.0`, Level-5 CNSA 2.0) with Seed-First 64-byte custody
//!   (`d || z`).
//! - **Byte-exact `INNVTKE1` Hybrid KEM Envelope**:
//!   `b"INNVTKE1"[8] || kem_ct[1568] || nonce[12] || tag[16] || ciphertext[N]` using
//!   `HKDF-SHA-512` with **raw 1,568-byte `kem_ct` salt**,
//!   `info = b"INNVT-HYBRID-KEM-AES256GCM-V1\0" || aad`, and
//!   `GCM AAD = b"INNVTKE1" || aad` (`aes-gcm 0.11.1` + `zeroize` on every secret buffer).
//! - **FIPS 204 `ML-DSA-87`** (`fips204 0.5.2`, Level-5 CNSA 2.0) with Seed-First 32-byte custody
//!   (`xi`) and mandatory domain separation (`context` 0..=255 bytes).
//! - **Canonical Composite `Ed25519 + ML-DSA-87`** (`ed25519-dalek 3.0.0` / `curve25519-dalek 5.1.1`,
//!   immune to `RUSTSEC-2026-0620`):
//!   transcript `M' = b"INNVT-COMP-SIG-V1\0" || context || [0x00] || SHA-512(message)`,
//!   unconditional non-short-circuiting `verify_strict(&M', &ed_sig) & ml_dsa_87::verify(&M', &ml_sig, context)`.

use aes_gcm::{
    Aes256Gcm,
    aead::{AeadInOut, KeyInit, array::Array},
};
use ed25519_dalek::{Signature as Ed25519Signature, Signer as Ed25519Signer, SigningKey, VerifyingKey};
use fips203::{
    ml_kem_1024,
    traits::{Decaps, Encaps, KeyGen as MlKemKeyGen, SerDes as MlKemSerDes},
};
use fips204::{
    ml_dsa_87,
    traits::{KeyGen as MlDsaKeyGen, SerDes as MlDsaSerDes, Signer as MlDsaSigner, Verifier as MlDsaVerifier},
};
use hkdf::Hkdf;
use sha2::{Digest, Sha512};
use subtle::ConstantTimeEq;
use thiserror::Error;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// FIPS 203 `ML-KEM-1024` encapsulation (public) key size (`1,568 B`).
pub const ML_KEM_1024_PUBLIC_KEY_BYTES: usize = ml_kem_1024::EK_LEN;
/// FIPS 203 `ML-KEM-1024` expanded decapsulation (private) key size (`3,168 B`).
pub const ML_KEM_1024_PRIVATE_KEY_BYTES: usize = ml_kem_1024::DK_LEN;
/// FIPS 203 `ML-KEM-1024` private seed size (`d[32] || z[32] = 64 B`).
pub const ML_KEM_1024_SEED_BYTES: usize = 64;
/// FIPS 203 `ML-KEM-1024` ciphertext size (`1,568 B`).
pub const ML_KEM_1024_CIPHERTEXT_BYTES: usize = ml_kem_1024::CT_LEN;
/// FIPS 203 `ML-KEM-1024` shared secret size (`32 B`).
pub const ML_KEM_1024_SHARED_SECRET_BYTES: usize = fips203::SSK_LEN;

/// FIPS 204 `ML-DSA-87` public verification key size (`2,592 B`).
pub const ML_DSA_87_PUBLIC_KEY_BYTES: usize = ml_dsa_87::PK_LEN;
/// FIPS 204 `ML-DSA-87` expanded private signing key size (`4,896 B`).
pub const ML_DSA_87_PRIVATE_KEY_BYTES: usize = ml_dsa_87::SK_LEN;
/// FIPS 204 `ML-DSA-87` private seed size (`xi[32] = 32 B`).
pub const ML_DSA_87_SEED_BYTES: usize = 32;
/// FIPS 204 `ML-DSA-87` signature size (`4,627 B`).
pub const ML_DSA_87_SIGNATURE_BYTES: usize = ml_dsa_87::SIG_LEN;

/// RFC 8032 `Ed25519` public key size (`32 B`).
pub const ED25519_PUBLIC_KEY_BYTES: usize = 32;
/// RFC 8032 `Ed25519` private seed size (`32 B`).
pub const ED25519_PRIVATE_KEY_BYTES: usize = 32;
/// RFC 8032 `Ed25519` signature size (`64 B`).
pub const ED25519_SIGNATURE_BYTES: usize = 64;

/// Composite `Ed25519 || ML-DSA-87` public key size (`2,624 B`).
pub const COMPOSITE_PUBLIC_KEY_BYTES: usize = ED25519_PUBLIC_KEY_BYTES + ML_DSA_87_PUBLIC_KEY_BYTES;
/// Composite `Ed25519 || ML-DSA-87` seed private key size (`64 B`).
pub const COMPOSITE_SEED_PRIVATE_KEY_BYTES: usize = ED25519_PRIVATE_KEY_BYTES + ML_DSA_87_SEED_BYTES;
/// Composite `Ed25519 || ML-DSA-87` expanded private key size (`4,928 B`).
pub const COMPOSITE_EXPANDED_PRIVATE_KEY_BYTES: usize =
    ED25519_PRIVATE_KEY_BYTES + ML_DSA_87_PRIVATE_KEY_BYTES;
/// Composite `Ed25519 || ML-DSA-87` signature size (`4,691 B`).
pub const COMPOSITE_SIGNATURE_BYTES: usize = ED25519_SIGNATURE_BYTES + ML_DSA_87_SIGNATURE_BYTES;

/// Maximum FIPS 204 / Innvt composite signature context length (`255 B`).
pub const MAX_SIGNATURE_CONTEXT_BYTES: usize = 255;

/// AES-256-GCM key size (`32 B`).
pub const AES_256_GCM_KEY_BYTES: usize = 32;
/// AES-256-GCM nonce size (`12 B`).
pub const AES_256_GCM_NONCE_BYTES: usize = 12;
/// AES-256-GCM authentication tag size (`16 B`).
pub const AES_256_GCM_TAG_BYTES: usize = 16;

/// Canonical 8-byte `INNVTKE1` hybrid envelope magic header.
pub const HYBRID_ENVELOPE_MAGIC: &[u8; 8] = b"INNVTKE1";
/// Canonical `HKDF-SHA-512` info prefix for `INNVTKE1` key derivation.
pub const HYBRID_HKDF_INFO_PREFIX: &[u8] = b"INNVT-HYBRID-KEM-AES256GCM-V1\0";
/// Canonical domain separation prefix for Composite `Ed25519 + ML-DSA-87` transcript `M'`.
pub const COMPOSITE_TRANSCRIPT_PREFIX: &[u8] = b"INNVT-COMP-SIG-V1\0";

/// Minimum byte length of a valid `INNVTKE1` envelope (`8 + 1568 + 12 + 16 = 1,604 B`).
pub const HYBRID_ENVELOPE_HEADER_BYTES: usize = HYBRID_ENVELOPE_MAGIC.len()
    + ML_KEM_1024_CIPHERTEXT_BYTES
    + AES_256_GCM_NONCE_BYTES
    + AES_256_GCM_TAG_BYTES;

/// Canonical signature context for Brahmand real-physics astronomical catalog & data-pack manifests.
pub const BRAHMAND_CATALOG_SIG_CONTEXT: &[u8] = b"brahmand-catalog-v1";
/// Canonical associated data for Brahmand encrypted offline observer/timeline backup envelopes.
pub const BRAHMAND_BACKUP_ENVELOPE_AAD: &[u8] = b"brahmand-observer-timeline-v1";

/// Typed fail-closed errors for Brahmand NSA CNSA 2.0 cryptographic operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PqcError {
    #[error("invalid key length: expected {expected}, got {actual} bytes")]
    InvalidKeyLength { expected: &'static str, actual: usize },

    #[error("invalid signature length: expected {expected} bytes, got {actual} bytes")]
    InvalidSignatureLength { expected: usize, actual: usize },

    #[error("signature context exceeds {max} bytes (got {actual} bytes)")]
    ContextTooLong { max: usize, actual: usize },

    #[error("invalid INNVTKE1 envelope: {0}")]
    InvalidEnvelope(&'static str),

    #[error("OS CSPRNG failure: {0}")]
    RngFailure(String),

    #[error("PQC key/cipher operation failed: {0}")]
    KeyOperationFailed(&'static str),

    #[error("INNVTKE1 authentication failed (tampered envelope, wrong key, or AAD mismatch)")]
    AuthenticationFailed,

    #[error("CNSA 2.0 signature verification failed")]
    SignatureVerificationFailed,
}

/// Zeroizing `ML-KEM-1024` keypair (`1,568 B` public key, `3,168 B` expanded private key, `64 B` seed).
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct MlKem1024KeyPair {
    #[zeroize(skip)]
    public_key: Vec<u8>,
    private_key: Vec<u8>,
    seed: Option<[u8; ML_KEM_1024_SEED_BYTES]>,
}

impl MlKem1024KeyPair {
    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    pub fn private_key(&self) -> &[u8] {
        &self.private_key
    }

    pub fn seed(&self) -> Option<&[u8; ML_KEM_1024_SEED_BYTES]> {
        self.seed.as_ref()
    }
}

/// Zeroizing `ML-DSA-87` keypair (`2,592 B` public key, `4,896 B` expanded private key, `32 B` seed).
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct MlDsa87KeyPair {
    #[zeroize(skip)]
    public_key: Vec<u8>,
    private_key: Vec<u8>,
    seed: Option<[u8; ML_DSA_87_SEED_BYTES]>,
}

impl MlDsa87KeyPair {
    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    pub fn private_key(&self) -> &[u8] {
        &self.private_key
    }

    pub fn seed(&self) -> Option<&[u8; ML_DSA_87_SEED_BYTES]> {
        self.seed.as_ref()
    }
}

/// Zeroizing Composite `Ed25519 + ML-DSA-87` keypair (`2,624 B` public, `64 B` seed, `4,928 B` expanded).
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct CompositeEd25519MlDsa87KeyPair {
    #[zeroize(skip)]
    public_key: Vec<u8>,
    seed_private_key: [u8; COMPOSITE_SEED_PRIVATE_KEY_BYTES],
    expanded_private_key: Vec<u8>,
}

impl CompositeEd25519MlDsa87KeyPair {
    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    pub fn seed_private_key(&self) -> &[u8; COMPOSITE_SEED_PRIVATE_KEY_BYTES] {
        &self.seed_private_key
    }

    pub fn expanded_private_key(&self) -> &[u8] {
        &self.expanded_private_key
    }
}

/// Compute CNSA 2.0 `SHA-512` digest (`64 B`).
pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    Sha512::digest(data).into()
}

/// Constant-time byte-slice equality using `subtle::ConstantTimeEq`.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    bool::from(a.ct_eq(b))
}

fn fill_os_random(dst: &mut [u8]) -> Result<(), PqcError> {
    getrandom::fill(dst).map_err(|e| PqcError::RngFailure(e.to_string()))
}

// ============================================================================
// 1. FIPS 203 ML-KEM-1024 (CNSA 2.0 Level-5)
// ============================================================================

/// Generate a fresh CSPRNG 64-byte `ML-KEM-1024` seed (`d[32] || z[32]`).
pub fn generate_ml_kem_1024_seed64() -> Result<Zeroizing<[u8; ML_KEM_1024_SEED_BYTES]>, PqcError> {
    let mut seed = Zeroizing::new([0u8; ML_KEM_1024_SEED_BYTES]);
    fill_os_random(seed.as_mut_slice())?;
    Ok(seed)
}

/// Deterministically derive an `ML-KEM-1024` keypair from a 64-byte seed (`d || z`),
/// byte-identical to `.NET 10` `MLKem.ImportPrivateSeed` and `BouncyCastlePqcCryptoProvider`.
pub fn keygen_ml_kem_1024_from_seed(seed64: &[u8]) -> Result<MlKem1024KeyPair, PqcError> {
    let seed_arr: [u8; ML_KEM_1024_SEED_BYTES] =
        seed64.try_into().map_err(|_| PqcError::InvalidKeyLength {
            expected: "64 (ML-KEM-1024 d||z seed)",
            actual: seed64.len(),
        })?;
    let mut d = Zeroizing::new([0u8; 32]);
    let mut z = Zeroizing::new([0u8; 32]);
    d.copy_from_slice(&seed_arr[..32]);
    z.copy_from_slice(&seed_arr[32..]);

    let (ek, dk) = ml_kem_1024::KG::keygen_from_seed(*d, *z);
    Ok(MlKem1024KeyPair {
        public_key: ek.into_bytes().to_vec(),
        private_key: dk.into_bytes().to_vec(),
        seed: Some(seed_arr),
    })
}

/// Generate a fresh Seed-First `ML-KEM-1024` keypair using OS CSPRNG.
pub fn generate_ml_kem_1024_keypair() -> Result<MlKem1024KeyPair, PqcError> {
    let seed = generate_ml_kem_1024_seed64()?;
    keygen_ml_kem_1024_from_seed(seed.as_slice())
}

/// Encapsulate a 32-byte shared secret against a `1,568 B` `ML-KEM-1024` public key.
pub fn encapsulate_ml_kem_1024(
    recipient_public_key: &[u8],
) -> Result<(Vec<u8>, Zeroizing<[u8; ML_KEM_1024_SHARED_SECRET_BYTES]>), PqcError> {
    let ek_arr: [u8; ML_KEM_1024_PUBLIC_KEY_BYTES] =
        recipient_public_key
            .try_into()
            .map_err(|_| PqcError::InvalidKeyLength {
                expected: "1568 (ML-KEM-1024 public key)",
                actual: recipient_public_key.len(),
            })?;
    let ek = ml_kem_1024::EncapsKey::try_from_bytes(ek_arr)
        .map_err(PqcError::KeyOperationFailed)?;
    let (ssk, ct) = ek.try_encaps().map_err(PqcError::KeyOperationFailed)?;
    Ok((ct.into_bytes().to_vec(), Zeroizing::new(ssk.into_bytes())))
}

/// Decapsulate a `1,568 B` `ML-KEM-1024` ciphertext using either a `64 B` seed or `3,168 B`
/// expanded decapsulation key. Performs FIPS 203 implicit rejection on invalid ciphertexts.
pub fn decapsulate_ml_kem_1024(
    recipient_private_key: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<[u8; ML_KEM_1024_SHARED_SECRET_BYTES]>, PqcError> {
    let ct_arr: [u8; ML_KEM_1024_CIPHERTEXT_BYTES] =
        ciphertext.try_into().map_err(|_| PqcError::InvalidEnvelope(
            "ML-KEM-1024 ciphertext must be 1,568 bytes",
        ))?;
    let ct = ml_kem_1024::CipherText::try_from_bytes(ct_arr)
        .map_err(PqcError::KeyOperationFailed)?;

    let dk = if recipient_private_key.len() == ML_KEM_1024_SEED_BYTES {
        let mut d = Zeroizing::new([0u8; 32]);
        let mut z = Zeroizing::new([0u8; 32]);
        d.copy_from_slice(&recipient_private_key[..32]);
        z.copy_from_slice(&recipient_private_key[32..]);
        let (_ek, dk) = ml_kem_1024::KG::keygen_from_seed(*d, *z);
        dk
    } else if recipient_private_key.len() == ML_KEM_1024_PRIVATE_KEY_BYTES {
        let mut dk_arr = Zeroizing::new([0u8; ML_KEM_1024_PRIVATE_KEY_BYTES]);
        dk_arr.copy_from_slice(recipient_private_key);
        ml_kem_1024::DecapsKey::try_from_bytes(*dk_arr)
            .map_err(PqcError::KeyOperationFailed)?
    } else {
        return Err(PqcError::InvalidKeyLength {
            expected: "64 (seed) or 3168 (ML-KEM-1024 private key)",
            actual: recipient_private_key.len(),
        });
    };

    let ssk = dk.try_decaps(&ct).map_err(PqcError::KeyOperationFailed)?;
    Ok(Zeroizing::new(ssk.into_bytes()))
}

// ============================================================================
// 2. Byte-Exact `.NET 10 <-> Rust` `INNVTKE1` Hybrid KEM Envelope
// ============================================================================

/// Build canonical `INNVTKE1` `HKDF-SHA-512` info (`b"INNVT-HYBRID-KEM-AES256GCM-V1\0" || aad`).
pub fn build_hybrid_hkdf_info(associated_data: &[u8]) -> Vec<u8> {
    let mut info = Vec::with_capacity(HYBRID_HKDF_INFO_PREFIX.len() + associated_data.len());
    info.extend_from_slice(HYBRID_HKDF_INFO_PREFIX);
    info.extend_from_slice(associated_data);
    info
}

/// Build canonical `INNVTKE1` `AES-256-GCM` AAD (`b"INNVTKE1" || aad`).
pub fn build_hybrid_gcm_aad(associated_data: &[u8]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(HYBRID_ENVELOPE_MAGIC.len() + associated_data.len());
    aad.extend_from_slice(HYBRID_ENVELOPE_MAGIC);
    aad.extend_from_slice(associated_data);
    aad
}

/// Seal `plaintext` into a byte-exact `INNVTKE1` hybrid envelope:
/// `b"INNVTKE1"[8] || kem_ct[1568] || nonce[12] || tag[16] || ciphertext[N]`.
///
/// Uses `HKDF-SHA-512` with the **raw 1,568-byte `kem_ct`** as salt and `Zeroizing` secret buffers.
pub fn seal_hybrid_envelope(
    recipient_public_key: &[u8],
    plaintext: &[u8],
    associated_data: &[u8],
) -> Result<Vec<u8>, PqcError> {
    let (kem_ct, shared_secret) = encapsulate_ml_kem_1024(recipient_public_key)?;
    let hkdf_info = build_hybrid_hkdf_info(associated_data);
    let gcm_aad = build_hybrid_gcm_aad(associated_data);

    let mut aes_key = Zeroizing::new([0u8; AES_256_GCM_KEY_BYTES]);
    Hkdf::<Sha512>::new(Some(&kem_ct), shared_secret.as_slice())
        .expand(&hkdf_info, aes_key.as_mut_slice())
        .map_err(|_| PqcError::KeyOperationFailed("HKDF-SHA-512 expand failed"))?;

    let mut nonce = [0u8; AES_256_GCM_NONCE_BYTES];
    fill_os_random(&mut nonce)?;

    let cipher = Aes256Gcm::new(&Array(*aes_key));
    let mut ciphertext = plaintext.to_vec();
    let tag = cipher
        .encrypt_inout_detached(&Array(nonce), &gcm_aad, ciphertext.as_mut_slice().into())
        .map_err(|_| PqcError::KeyOperationFailed("AES-256-GCM encryption failed"))?;

    let mut envelope = Vec::with_capacity(HYBRID_ENVELOPE_HEADER_BYTES + ciphertext.len());
    envelope.extend_from_slice(HYBRID_ENVELOPE_MAGIC);
    envelope.extend_from_slice(&kem_ct);
    envelope.extend_from_slice(&nonce);
    envelope.extend_from_slice(tag.as_slice());
    envelope.extend_from_slice(&ciphertext);
    Ok(envelope)
}

/// Open and authenticate an `INNVTKE1` hybrid envelope using either a `64 B` seed or `3,168 B`
/// expanded `ML-KEM-1024` private key. Zeroizes shared secret, AES key, and failed plaintext buffers.
pub fn open_hybrid_envelope(
    recipient_private_key: &[u8],
    envelope: &[u8],
    associated_data: &[u8],
) -> Result<Vec<u8>, PqcError> {
    if envelope.len() < HYBRID_ENVELOPE_HEADER_BYTES {
        return Err(PqcError::InvalidEnvelope("envelope shorter than 1,604-byte header"));
    }
    if !constant_time_eq(&envelope[..HYBRID_ENVELOPE_MAGIC.len()], HYBRID_ENVELOPE_MAGIC) {
        return Err(PqcError::InvalidEnvelope("magic header does not match INNVTKE1"));
    }

    let kem_start = HYBRID_ENVELOPE_MAGIC.len();
    let nonce_start = kem_start + ML_KEM_1024_CIPHERTEXT_BYTES;
    let tag_start = nonce_start + AES_256_GCM_NONCE_BYTES;
    let ct_start = tag_start + AES_256_GCM_TAG_BYTES;

    let kem_ct = &envelope[kem_start..nonce_start];
    let nonce_arr: [u8; AES_256_GCM_NONCE_BYTES] = envelope[nonce_start..tag_start]
        .try_into()
        .map_err(|_| PqcError::InvalidEnvelope("invalid nonce slice"))?;
    let tag_arr: [u8; AES_256_GCM_TAG_BYTES] = envelope[tag_start..ct_start]
        .try_into()
        .map_err(|_| PqcError::InvalidEnvelope("invalid tag slice"))?;
    let ciphertext = &envelope[ct_start..];

    let shared_secret = decapsulate_ml_kem_1024(recipient_private_key, kem_ct)?;
    let hkdf_info = build_hybrid_hkdf_info(associated_data);
    let gcm_aad = build_hybrid_gcm_aad(associated_data);

    let mut aes_key = Zeroizing::new([0u8; AES_256_GCM_KEY_BYTES]);
    Hkdf::<Sha512>::new(Some(kem_ct), shared_secret.as_slice())
        .expand(&hkdf_info, aes_key.as_mut_slice())
        .map_err(|_| PqcError::KeyOperationFailed("HKDF-SHA-512 expand failed"))?;

    let cipher = Aes256Gcm::new(&Array(*aes_key));
    let mut plaintext_buf = Zeroizing::new(ciphertext.to_vec());
    cipher
        .decrypt_inout_detached(
            &Array(nonce_arr),
            &gcm_aad,
            plaintext_buf.as_mut_slice().into(),
            &Array(tag_arr),
        )
        .map_err(|_| PqcError::AuthenticationFailed)?;

    Ok(std::mem::take(&mut *plaintext_buf))
}

/// Seal a Brahmand offline timeline/observer backup payload into an `INNVTKE1` envelope bound to
/// [`BRAHMAND_BACKUP_ENVELOPE_AAD`].
pub fn seal_brahmand_backup_envelope(
    recipient_public_key: &[u8],
    backup_payload: &[u8],
) -> Result<Vec<u8>, PqcError> {
    seal_hybrid_envelope(recipient_public_key, backup_payload, BRAHMAND_BACKUP_ENVELOPE_AAD)
}

/// Open a Brahmand offline timeline/observer backup `INNVTKE1` envelope bound to
/// [`BRAHMAND_BACKUP_ENVELOPE_AAD`].
pub fn open_brahmand_backup_envelope(
    recipient_private_key: &[u8],
    envelope: &[u8],
) -> Result<Vec<u8>, PqcError> {
    open_hybrid_envelope(recipient_private_key, envelope, BRAHMAND_BACKUP_ENVELOPE_AAD)
}

// ============================================================================
// 3. FIPS 204 ML-DSA-87 (CNSA 2.0 Level-5)
// ============================================================================

/// Generate a fresh CSPRNG 32-byte `ML-DSA-87` private seed (`xi`).
pub fn generate_ml_dsa_87_seed32() -> Result<Zeroizing<[u8; ML_DSA_87_SEED_BYTES]>, PqcError> {
    let mut seed = Zeroizing::new([0u8; ML_DSA_87_SEED_BYTES]);
    fill_os_random(seed.as_mut_slice())?;
    Ok(seed)
}

/// Deterministically derive an `ML-DSA-87` keypair from a 32-byte seed (`xi`),
/// byte-identical to `.NET 10` `MLDsa.ImportMLDsaPrivateSeed` and `BouncyCastlePqcCryptoProvider`.
pub fn keygen_ml_dsa_87_from_seed(seed32: &[u8]) -> Result<MlDsa87KeyPair, PqcError> {
    let xi: [u8; ML_DSA_87_SEED_BYTES] =
        seed32.try_into().map_err(|_| PqcError::InvalidKeyLength {
            expected: "32 (ML-DSA-87 xi seed)",
            actual: seed32.len(),
        })?;
    let (pk, sk) = ml_dsa_87::KG::keygen_from_seed(&xi);
    Ok(MlDsa87KeyPair {
        public_key: pk.into_bytes().to_vec(),
        private_key: sk.into_bytes().to_vec(),
        seed: Some(xi),
    })
}

/// Generate a fresh Seed-First `ML-DSA-87` keypair using OS CSPRNG.
pub fn generate_ml_dsa_87_keypair() -> Result<MlDsa87KeyPair, PqcError> {
    let seed = generate_ml_dsa_87_seed32()?;
    keygen_ml_dsa_87_from_seed(seed.as_slice())
}

/// Sign `message` with FIPS 204 `ML-DSA-87` under domain `context` (`0..=255 B`) using either
/// a `32 B` seed (`xi`) or a `4,896 B` expanded private key.
pub fn sign_ml_dsa_87(
    private_key: &[u8],
    message: &[u8],
    context: &[u8],
) -> Result<Vec<u8>, PqcError> {
    if context.len() > MAX_SIGNATURE_CONTEXT_BYTES {
        return Err(PqcError::ContextTooLong {
            max: MAX_SIGNATURE_CONTEXT_BYTES,
            actual: context.len(),
        });
    }

    let sk = if private_key.len() == ML_DSA_87_SEED_BYTES {
        let mut xi = Zeroizing::new([0u8; ML_DSA_87_SEED_BYTES]);
        xi.copy_from_slice(private_key);
        let (_pk, sk) = ml_dsa_87::KG::keygen_from_seed(&xi);
        sk
    } else if private_key.len() == ML_DSA_87_PRIVATE_KEY_BYTES {
        let mut sk_arr = Zeroizing::new([0u8; ML_DSA_87_PRIVATE_KEY_BYTES]);
        sk_arr.copy_from_slice(private_key);
        ml_dsa_87::PrivateKey::try_from_bytes(*sk_arr).map_err(PqcError::KeyOperationFailed)?
    } else {
        return Err(PqcError::InvalidKeyLength {
            expected: "32 (seed) or 4896 (ML-DSA-87 private key)",
            actual: private_key.len(),
        });
    };

    let sig = sk
        .try_sign(message, context)
        .map_err(PqcError::KeyOperationFailed)?;
    Ok(sig.to_vec())
}

/// Verify a `4,627 B` FIPS 204 `ML-DSA-87` signature against a `2,592 B` public key and `context`.
pub fn verify_ml_dsa_87(
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
    context: &[u8],
) -> bool {
    if context.len() > MAX_SIGNATURE_CONTEXT_BYTES {
        return false;
    }
    let Ok(pk_arr): Result<[u8; ML_DSA_87_PUBLIC_KEY_BYTES], _> = public_key.try_into() else {
        return false;
    };
    let Ok(sig_arr): Result<[u8; ML_DSA_87_SIGNATURE_BYTES], _> = signature.try_into() else {
        return false;
    };
    let Ok(pk) = ml_dsa_87::PublicKey::try_from_bytes(pk_arr) else {
        return false;
    };
    pk.verify(message, &sig_arr, context)
}

// ============================================================================
// 4. Canonical Composite `Ed25519 + ML-DSA-87` (`INNVT-COMP-SIG-V1`)
// ============================================================================

/// Build canonical composite signature domain transcript:
/// `M' = b"INNVT-COMP-SIG-V1\0" || context (0..=255 B) || [0x00] || SHA-512(message)[64]`.
pub fn build_composite_transcript(message: &[u8], context: &[u8]) -> Result<Vec<u8>, PqcError> {
    if context.len() > MAX_SIGNATURE_CONTEXT_BYTES {
        return Err(PqcError::ContextTooLong {
            max: MAX_SIGNATURE_CONTEXT_BYTES,
            actual: context.len(),
        });
    }
    let digest = sha512_bytes(message);
    let mut out =
        Vec::with_capacity(COMPOSITE_TRANSCRIPT_PREFIX.len() + context.len() + 1 + digest.len());
    out.extend_from_slice(COMPOSITE_TRANSCRIPT_PREFIX);
    out.extend_from_slice(context);
    out.push(0x00);
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Deterministically derive a Composite `Ed25519 + ML-DSA-87` keypair from a `64 B` seed
/// (`ed25519_sk[32] || ml_dsa_87_xi[32]`).
pub fn keygen_composite_from_seed64(
    seed64: &[u8],
) -> Result<CompositeEd25519MlDsa87KeyPair, PqcError> {
    let seed_arr: [u8; COMPOSITE_SEED_PRIVATE_KEY_BYTES] =
        seed64.try_into().map_err(|_| PqcError::InvalidKeyLength {
            expected: "64 (Ed25519[32] || ML-DSA-87 xi[32])",
            actual: seed64.len(),
        })?;
    let mut ed_seed = Zeroizing::new([0u8; ED25519_PRIVATE_KEY_BYTES]);
    let mut ml_seed = Zeroizing::new([0u8; ML_DSA_87_SEED_BYTES]);
    ed_seed.copy_from_slice(&seed_arr[..ED25519_PRIVATE_KEY_BYTES]);
    ml_seed.copy_from_slice(&seed_arr[ED25519_PRIVATE_KEY_BYTES..]);

    let ed_sk = SigningKey::from_bytes(&ed_seed);
    let ed_pk = ed_sk.verifying_key().to_bytes();
    let (ml_pk, ml_sk) = ml_dsa_87::KG::keygen_from_seed(&ml_seed);

    let mut public_key = Vec::with_capacity(COMPOSITE_PUBLIC_KEY_BYTES);
    public_key.extend_from_slice(&ed_pk);
    public_key.extend_from_slice(&ml_pk.into_bytes());

    let mut expanded_private_key = Vec::with_capacity(COMPOSITE_EXPANDED_PRIVATE_KEY_BYTES);
    expanded_private_key.extend_from_slice(ed_seed.as_slice());
    expanded_private_key.extend_from_slice(&ml_sk.into_bytes());

    Ok(CompositeEd25519MlDsa87KeyPair {
        public_key,
        seed_private_key: seed_arr,
        expanded_private_key,
    })
}

/// Generate a fresh Composite `Ed25519 + ML-DSA-87` keypair using OS CSPRNG.
pub fn generate_composite_keypair() -> Result<CompositeEd25519MlDsa87KeyPair, PqcError> {
    let mut seed64 = Zeroizing::new([0u8; COMPOSITE_SEED_PRIVATE_KEY_BYTES]);
    fill_os_random(seed64.as_mut_slice())?;
    keygen_composite_from_seed64(seed64.as_slice())
}

/// Sign `message` with Composite `Ed25519 + ML-DSA-87` under `context` (`0..=255 B`), accepting
/// either a `64 B` seed private key or `4,928 B` expanded private key.
pub fn sign_composite(
    private_key: &[u8],
    message: &[u8],
    context: &[u8],
) -> Result<Vec<u8>, PqcError> {
    if private_key.len() != COMPOSITE_SEED_PRIVATE_KEY_BYTES
        && private_key.len() != COMPOSITE_EXPANDED_PRIVATE_KEY_BYTES
    {
        return Err(PqcError::InvalidKeyLength {
            expected: "64 (seed) or 4928 (Composite Ed25519+ML-DSA-87 private key)",
            actual: private_key.len(),
        });
    }
    let transcript = build_composite_transcript(message, context)?;

    let mut ed_seed = Zeroizing::new([0u8; ED25519_PRIVATE_KEY_BYTES]);
    ed_seed.copy_from_slice(&private_key[..ED25519_PRIVATE_KEY_BYTES]);
    let ed_sk = SigningKey::from_bytes(&ed_seed);
    let ed_sig = ed_sk.sign(&transcript).to_bytes();

    let ml_key = &private_key[ED25519_PRIVATE_KEY_BYTES..];
    let ml_sig = sign_ml_dsa_87(ml_key, &transcript, context)?;

    let mut combined = Vec::with_capacity(COMPOSITE_SIGNATURE_BYTES);
    combined.extend_from_slice(&ed_sig);
    combined.extend_from_slice(&ml_sig);
    Ok(combined)
}

/// Strictly verify an Ed25519 signature via `VerifyingKey::verify_strict` (rejects malleable
/// non-canonical scalars `S >= L` and small-order keys).
pub fn verify_ed25519_strict(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let Ok(pk_arr): Result<[u8; ED25519_PUBLIC_KEY_BYTES], _> = public_key.try_into() else {
        return false;
    };
    let Ok(sig_arr): Result<[u8; ED25519_SIGNATURE_BYTES], _> = signature.try_into() else {
        return false;
    };
    let Ok(vk) = VerifyingKey::from_bytes(&pk_arr) else {
        return false;
    };
    let sig = Ed25519Signature::from_bytes(&sig_arr);
    vk.verify_strict(message, &sig).is_ok()
}

/// Verify a `4,691 B` Composite `Ed25519 + ML-DSA-87` signature against a `2,624 B` public key.
///
/// Unconditionally evaluates **both** `verify_strict` (Ed25519) AND `ML-DSA-87::verify` with
/// bitwise `&` (no short-circuiting), rejecting isolated tampering of either half!
pub fn verify_composite(
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
    context: &[u8],
) -> bool {
    if public_key.len() != COMPOSITE_PUBLIC_KEY_BYTES
        || signature.len() != COMPOSITE_SIGNATURE_BYTES
    {
        return false;
    }
    let Ok(transcript) = build_composite_transcript(message, context) else {
        return false;
    };

    let ed_pk = &public_key[..ED25519_PUBLIC_KEY_BYTES];
    let ml_pk = &public_key[ED25519_PUBLIC_KEY_BYTES..];
    let ed_sig = &signature[..ED25519_SIGNATURE_BYTES];
    let ml_sig = &signature[ED25519_SIGNATURE_BYTES..];

    let ed_ok = verify_ed25519_strict(ed_pk, &transcript, ed_sig);
    let ml_ok = verify_ml_dsa_87(ml_pk, &transcript, ml_sig, context);
    ed_ok & ml_ok
}

/// Sign a Brahmand astronomical catalog/data-pack manifest using Composite `Ed25519 + ML-DSA-87`
/// bound to [`BRAHMAND_CATALOG_SIG_CONTEXT`] (`"brahmand-catalog-v1"`).
pub fn sign_catalog_manifest_composite(
    private_key: &[u8],
    canonical_manifest_bytes: &[u8],
) -> Result<Vec<u8>, PqcError> {
    sign_composite(private_key, canonical_manifest_bytes, BRAHMAND_CATALOG_SIG_CONTEXT)
}

/// Verify a Brahmand astronomical catalog/data-pack manifest Composite `Ed25519 + ML-DSA-87`
/// signature bound to [`BRAHMAND_CATALOG_SIG_CONTEXT`] (`"brahmand-catalog-v1"`).
pub fn verify_catalog_manifest_composite(
    public_key: &[u8],
    canonical_manifest_bytes: &[u8],
    signature: &[u8],
) -> bool {
    verify_composite(
        public_key,
        canonical_manifest_bytes,
        signature,
        BRAHMAND_CATALOG_SIG_CONTEXT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ml_kem_1024_seed_determinism_and_implicit_rejection() {
        let seed = [0x42u8; ML_KEM_1024_SEED_BYTES];
        let kp_a = keygen_ml_kem_1024_from_seed(&seed).expect("deterministic seed keygen A");
        let kp_b = keygen_ml_kem_1024_from_seed(&seed).expect("deterministic seed keygen B");
        assert_eq!(kp_a.public_key().len(), ML_KEM_1024_PUBLIC_KEY_BYTES);
        assert_eq!(kp_a.private_key().len(), ML_KEM_1024_PRIVATE_KEY_BYTES);
        assert_eq!(kp_a.public_key(), kp_b.public_key());
        assert_eq!(kp_a.private_key(), kp_b.private_key());

        let (ct, ss_enc) = encapsulate_ml_kem_1024(kp_a.public_key()).expect("encapsulate");
        assert_eq!(ct.len(), ML_KEM_1024_CIPHERTEXT_BYTES);

        // Both expanded private key and 64-byte seed must decapsulate identically.
        let ss_dec_expanded =
            decapsulate_ml_kem_1024(kp_a.private_key(), &ct).expect("decaps expanded");
        let ss_dec_seed = decapsulate_ml_kem_1024(&seed, &ct).expect("decaps seed");
        assert!(constant_time_eq(ss_enc.as_slice(), ss_dec_expanded.as_slice()));
        assert!(constant_time_eq(ss_enc.as_slice(), ss_dec_seed.as_slice()));

        // Tampering ciphertext triggers FIPS 203 implicit rejection (different pseudorandom secret).
        let mut tampered_ct = ct.clone();
        tampered_ct[17] ^= 0x80;
        let ss_tampered = decapsulate_ml_kem_1024(kp_a.private_key(), &tampered_ct)
            .expect("implicit rejection yields pseudorandom secret");
        assert!(!constant_time_eq(ss_enc.as_slice(), ss_tampered.as_slice()));
    }

    #[test]
    fn innvtke1_hybrid_envelope_wire_layout_and_tamper_rejection() {
        let kp = generate_ml_kem_1024_keypair().expect("ml-kem-1024 keypair");
        let payload = br#"{"observer":"Kochi, India","lat":9.9312,"lon":76.2673,"epoch":"2026-12-30T08:30:00Z"}"#;

        let envelope =
            seal_brahmand_backup_envelope(kp.public_key(), payload).expect("seal INNVTKE1");
        assert_eq!(envelope.len(), HYBRID_ENVELOPE_HEADER_BYTES + payload.len());
        assert_eq!(&envelope[..8], b"INNVTKE1");

        // Round-trip with both expanded dk and 64-byte seed.
        let opened = open_brahmand_backup_envelope(kp.private_key(), &envelope)
            .expect("open with expanded key");
        assert_eq!(opened, payload);

        let opened_seed = open_brahmand_backup_envelope(kp.seed().expect("seed present"), &envelope)
            .expect("open with seed");
        assert_eq!(opened_seed, payload);

        // 1. Magic header tamper
        let mut bad_magic = envelope.clone();
        bad_magic[7] = b'2';
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &bad_magic),
            Err(PqcError::InvalidEnvelope(_))
        ));

        // 2. KEM ciphertext tamper (changes HKDF salt + implicit-reject shared secret)
        let mut bad_kem = envelope.clone();
        bad_kem[8 + 42] ^= 0x01;
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &bad_kem),
            Err(PqcError::AuthenticationFailed)
        ));

        // 3. Nonce tamper
        let mut bad_nonce = envelope.clone();
        bad_nonce[8 + ML_KEM_1024_CIPHERTEXT_BYTES + 3] ^= 0x20;
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &bad_nonce),
            Err(PqcError::AuthenticationFailed)
        ));

        // 4. Tag tamper
        let mut bad_tag = envelope.clone();
        bad_tag[8 + ML_KEM_1024_CIPHERTEXT_BYTES + AES_256_GCM_NONCE_BYTES + 5] ^= 0x40;
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &bad_tag),
            Err(PqcError::AuthenticationFailed)
        ));

        // 5. Ciphertext body tamper
        let mut bad_body = envelope.clone();
        *bad_body.last_mut().expect("non-empty") ^= 0xFF;
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &bad_body),
            Err(PqcError::AuthenticationFailed)
        ));

        // 6. Wrong AAD rejection
        assert!(matches!(
            open_hybrid_envelope(kp.private_key(), &envelope, b"wrong-aad"),
            Err(PqcError::AuthenticationFailed)
        ));

        // 7. Wrong recipient key rejection
        let other = generate_ml_kem_1024_keypair().expect("other recipient");
        assert!(matches!(
            open_brahmand_backup_envelope(other.private_key(), &envelope),
            Err(PqcError::AuthenticationFailed)
        ));

        // 8. Truncated envelope rejection
        assert!(matches!(
            open_brahmand_backup_envelope(kp.private_key(), &envelope[..HYBRID_ENVELOPE_HEADER_BYTES - 1]),
            Err(PqcError::InvalidEnvelope(_))
        ));
    }

    #[test]
    fn ml_dsa_87_deterministic_seed_context_binding_and_tamper_rejection() {
        let seed = [0xA5u8; ML_DSA_87_SEED_BYTES];
        let kp_a = keygen_ml_dsa_87_from_seed(&seed).expect("seed keygen A");
        let kp_b = keygen_ml_dsa_87_from_seed(&seed).expect("seed keygen B");
        assert_eq!(kp_a.public_key(), kp_b.public_key());
        assert_eq!(kp_a.private_key(), kp_b.private_key());
        assert_eq!(kp_a.public_key().len(), ML_DSA_87_PUBLIC_KEY_BYTES);
        assert_eq!(kp_a.private_key().len(), ML_DSA_87_PRIVATE_KEY_BYTES);

        let manifest = b"de440s.bsp:sha256:verified;pck00011.tpc:sha256:verified";
        let sig_expanded = sign_ml_dsa_87(kp_a.private_key(), manifest, BRAHMAND_CATALOG_SIG_CONTEXT)
            .expect("sign expanded");
        let sig_seed =
            sign_ml_dsa_87(&seed, manifest, BRAHMAND_CATALOG_SIG_CONTEXT).expect("sign seed");
        assert_eq!(sig_expanded.len(), ML_DSA_87_SIGNATURE_BYTES);
        assert_eq!(sig_seed.len(), ML_DSA_87_SIGNATURE_BYTES);

        assert!(verify_ml_dsa_87(
            kp_a.public_key(),
            manifest,
            &sig_expanded,
            BRAHMAND_CATALOG_SIG_CONTEXT
        ));
        assert!(verify_ml_dsa_87(
            kp_a.public_key(),
            manifest,
            &sig_seed,
            BRAHMAND_CATALOG_SIG_CONTEXT
        ));

        // Context mismatch must fail closed.
        assert!(!verify_ml_dsa_87(
            kp_a.public_key(),
            manifest,
            &sig_expanded,
            b"wrong-context"
        ));
        // Message tamper must fail closed.
        assert!(!verify_ml_dsa_87(
            kp_a.public_key(),
            b"de440s.bsp:sha256:TAMPERED",
            &sig_expanded,
            BRAHMAND_CATALOG_SIG_CONTEXT
        ));
        // Signature tamper must fail closed.
        let mut bad_sig = sig_expanded.clone();
        bad_sig[100] ^= 0x01;
        assert!(!verify_ml_dsa_87(
            kp_a.public_key(),
            manifest,
            &bad_sig,
            BRAHMAND_CATALOG_SIG_CONTEXT
        ));
    }

    #[test]
    fn composite_ed25519_ml_dsa_87_catalog_manifest_rejects_isolated_half_tampering() {
        let kp = generate_composite_keypair().expect("composite keypair");
        assert_eq!(kp.public_key().len(), COMPOSITE_PUBLIC_KEY_BYTES);
        assert_eq!(kp.seed_private_key().len(), COMPOSITE_SEED_PRIVATE_KEY_BYTES);
        assert_eq!(
            kp.expanded_private_key().len(),
            COMPOSITE_EXPANDED_PRIVATE_KEY_BYTES
        );

        let catalog_manifest =
            br#"{"schema":"brahmand-catalog-v1","de440s":"verified","gaia_dr3_stars":40001}"#;

        // Verify domain transcript exact wire prefix + 0x00 + SHA-512(msg)
        let transcript =
            build_composite_transcript(catalog_manifest, BRAHMAND_CATALOG_SIG_CONTEXT)
                .expect("build transcript");
        assert!(transcript.starts_with(b"INNVT-COMP-SIG-V1\0brahmand-catalog-v1\0"));
        assert_eq!(
            transcript.len(),
            COMPOSITE_TRANSCRIPT_PREFIX.len() + BRAHMAND_CATALOG_SIG_CONTEXT.len() + 1 + 64
        );
        assert_eq!(
            &transcript[transcript.len() - 64..],
            &sha512_bytes(catalog_manifest)
        );

        // Both seed and expanded private keys sign cleanly and verify.
        let sig_seed = sign_catalog_manifest_composite(kp.seed_private_key(), catalog_manifest)
            .expect("sign composite from seed");
        let sig_expanded =
            sign_catalog_manifest_composite(kp.expanded_private_key(), catalog_manifest)
                .expect("sign composite from expanded");
        assert_eq!(sig_seed.len(), COMPOSITE_SIGNATURE_BYTES);
        assert_eq!(sig_expanded.len(), COMPOSITE_SIGNATURE_BYTES);
        assert!(verify_catalog_manifest_composite(
            kp.public_key(),
            catalog_manifest,
            &sig_seed
        ));
        assert!(verify_catalog_manifest_composite(
            kp.public_key(),
            catalog_manifest,
            &sig_expanded
        ));

        // 1. Isolated Ed25519 half tamper (bytes 0..64) MUST be rejected even though ML-DSA-87 half is valid!
        let mut tampered_ed = sig_seed.clone();
        tampered_ed[12] ^= 0x04;
        assert!(!verify_catalog_manifest_composite(
            kp.public_key(),
            catalog_manifest,
            &tampered_ed
        ));

        // 2. Isolated ML-DSA-87 half tamper (bytes 64..4691) MUST be rejected even though Ed25519 half is valid!
        let mut tampered_ml = sig_seed.clone();
        tampered_ml[ED25519_SIGNATURE_BYTES + 250] ^= 0x10;
        assert!(!verify_catalog_manifest_composite(
            kp.public_key(),
            catalog_manifest,
            &tampered_ml
        ));

        // 3. Wrong context MUST be rejected.
        assert!(!verify_composite(
            kp.public_key(),
            catalog_manifest,
            &sig_seed,
            b"other-context-v1"
        ));

        // 4. Context > 255 bytes MUST be rejected fail-closed.
        let huge_ctx = [b'x'; MAX_SIGNATURE_CONTEXT_BYTES + 1];
        assert!(matches!(
            sign_composite(kp.seed_private_key(), catalog_manifest, &huge_ctx),
            Err(PqcError::ContextTooLong { .. })
        ));
        assert!(!verify_composite(
            kp.public_key(),
            catalog_manifest,
            &sig_seed,
            &huge_ctx
        ));
    }

    #[test]
    fn ed25519_verify_strict_rejects_rfc8032_non_canonical_scalar_and_accepts_tv1() {
        // RFC 8032 Section 7.1 Test Vector 1 (empty message)
        let pk_tv1: [u8; 32] = [
            0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64,
            0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68,
            0xf7, 0x07, 0x51, 0x1a,
        ];
        let sig_tv1: [u8; 64] = [
            0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e,
            0x82, 0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65,
            0x22, 0x49, 0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e,
            0x39, 0x70, 0x1c, 0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24,
            0x65, 0x51, 0x41, 0x43, 0x8e, 0x7a, 0x10, 0x0b,
        ];
        assert!(verify_ed25519_strict(&pk_tv1, b"", &sig_tv1));

        // Adding Ed25519 group order L to S yields a non-canonical S >= L signature -> MUST fail!
        let l_le: [u8; 32] = [
            0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9,
            0xde, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x10,
        ];
        let mut malleable = sig_tv1;
        let mut carry = 0u16;
        for i in 0..32 {
            let sum = u16::from(malleable[32 + i]) + u16::from(l_le[i]) + carry;
            malleable[32 + i] = (sum & 0xFF) as u8;
            carry = sum >> 8;
        }
        assert!(!verify_ed25519_strict(&pk_tv1, b"", &malleable));

        // Small-order & Edwards25519 identity torsion public keys MUST fail strict verification.
        let zero_pk = [0u8; 32];
        assert!(!verify_ed25519_strict(&zero_pk, b"", &sig_tv1));
        let mut identity_pk = [0u8; 32];
        identity_pk[0] = 1;
        assert!(!verify_ed25519_strict(&identity_pk, b"", &sig_tv1));
    }
}
