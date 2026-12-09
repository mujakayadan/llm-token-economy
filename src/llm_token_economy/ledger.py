"""Unified single-currency ledger with payment channels and mint/burn accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AccountRole(str, Enum):
    USER = "user"
    GPU_PROVIDER = "gpu_provider"
    VIRTUAL_AGENT = "virtual_agent"
    PHYSICAL_ROBOT = "physical_robot"
    TREASURY = "treasury"


@dataclass
class Account:
    account_id: str
    role: AccountRole
    balance: float = 0.0
    staked: float = 0.0


@dataclass
class PaymentChannel:
    """Bidirectional state channel for high-frequency token-streaming and robot actuation."""

    channel_id: str
    payer_id: str
    payee_id: str
    locked_deposit: float
    spent: float = 0.0
    nonce: int = 0
    is_open: bool = True

    def stream_payment(self, amount: float) -> bool:
        """Authorize an off-chain micropayment if sufficient deposit remains."""
        if not self.is_open or amount < 0:
            return False
        if self.spent + amount > self.locked_deposit + 1e-12:
            return False
        self.spent += amount
        self.nonce += 1
        return True


@dataclass
class UnifiedLedger:
    """Single-currency blockchain ledger tracking supply, stakes, and channels."""

    accounts: dict[str, Account] = field(default_factory=dict)
    channels: dict[str, PaymentChannel] = field(default_factory=dict)
    total_supply: float = 0.0
    total_minted: float = 0.0
    total_burned: float = 0.0
    total_slashed: float = 0.0
    l1_tx_count: int = 0
    channel_tx_count: int = 0

    def create_account(
        self,
        account_id: str,
        role: AccountRole,
        initial_balance: float = 0.0,
        initial_stake: float = 0.0,
    ) -> Account:
        if account_id in self.accounts:
            raise ValueError(f"Account {account_id} already exists")
        if initial_balance < 0 or initial_stake < 0:
            raise ValueError("Initial balances must be non-negative")
        acct = Account(
            account_id=account_id,
            role=role,
            balance=initial_balance,
            staked=initial_stake,
        )
        self.accounts[account_id] = acct
        added = initial_balance + initial_stake
        self.total_supply += added
        self.total_minted += added
        return acct

    def mint(self, account_id: str, amount: float) -> None:
        """Mint new currency units backed by verified GPU compute delivery."""
        if amount < 0:
            raise ValueError("Mint amount must be non-negative")
        acct = self.accounts[account_id]
        acct.balance += amount
        self.total_supply += amount
        self.total_minted += amount
        self.l1_tx_count += 1

    def burn(self, account_id: str, amount: float) -> bool:
        """Burn currency units upon inference, GPU, or energy consumption."""
        if amount < 0:
            raise ValueError("Burn amount must be non-negative")
        acct = self.accounts[account_id]
        if acct.balance + 1e-12 < amount:
            return False
        acct.balance = max(0.0, acct.balance - amount)
        self.total_supply = max(0.0, self.total_supply - amount)
        self.total_burned += amount
        self.l1_tx_count += 1
        return True

    def transfer(self, from_id: str, to_id: str, amount: float) -> bool:
        """Execute an L1 single-currency payment between any two participants."""
        if amount < 0:
            raise ValueError("Transfer amount must be non-negative")
        src = self.accounts[from_id]
        dst = self.accounts[to_id]
        if src.balance + 1e-12 < amount:
            return False
        src.balance = max(0.0, src.balance - amount)
        dst.balance += amount
        self.l1_tx_count += 1
        return True

    def slash(self, provider_id: str, amount: float) -> float:
        """Slash staked collateral from a dishonest GPU or oracle node and burn it."""
        if amount < 0:
            raise ValueError("Slash amount must be non-negative")
        acct = self.accounts[provider_id]
        slashed = min(acct.staked, amount)
        acct.staked -= slashed
        self.total_supply = max(0.0, self.total_supply - slashed)
        self.total_burned += slashed
        self.total_slashed += slashed
        self.l1_tx_count += 1
        return slashed

    def open_channel(
        self,
        channel_id: str,
        payer_id: str,
        payee_id: str,
        deposit: float,
    ) -> PaymentChannel:
        """Lock funds from payer into an off-chain bidirectional state channel."""
        if channel_id in self.channels:
            raise ValueError(f"Channel {channel_id} already exists")
        payer = self.accounts[payer_id]
        if deposit <= 0 or payer.balance + 1e-12 < deposit:
            raise ValueError("Insufficient balance for channel deposit")
        payer.balance = max(0.0, payer.balance - deposit)
        channel = PaymentChannel(
            channel_id=channel_id,
            payer_id=payer_id,
            payee_id=payee_id,
            locked_deposit=deposit,
        )
        self.channels[channel_id] = channel
        self.l1_tx_count += 1
        return channel

    def stream_channel(self, channel_id: str, amount: float) -> bool:
        """Record an off-chain micropayment in the state channel."""
        channel = self.channels[channel_id]
        ok = channel.stream_payment(amount)
        if ok:
            self.channel_tx_count += 1
        return ok

    def close_channel(self, channel_id: str, burn_fraction: float = 0.0) -> tuple[float, float]:
        """Settle channel on L1, optionally burning a protocol fee fraction."""
        channel = self.channels[channel_id]
        if not channel.is_open:
            raise ValueError(f"Channel {channel_id} already closed")
        if not 0.0 <= burn_fraction <= 1.0:
            raise ValueError("burn_fraction must be in [0, 1]")

        payer = self.accounts[channel.payer_id]
        payee = self.accounts[channel.payee_id]
        burned = channel.spent * burn_fraction
        payee_payout = channel.spent - burned
        refund = max(0.0, channel.locked_deposit - channel.spent)

        payer.balance += refund
        payee.balance += payee_payout
        self.total_supply = max(0.0, self.total_supply - burned)
        self.total_burned += burned
        channel.is_open = False
        self.l1_tx_count += 1
        return payee_payout, burned

    def circulating_and_locked_supply(self) -> float:
        """Return exact sum of account balances, stakes, and open channel deposits."""
        acct_sum = sum(a.balance + a.staked for a in self.accounts.values())
        channel_sum = sum(c.locked_deposit for c in self.channels.values() if c.is_open)
        return acct_sum + channel_sum
