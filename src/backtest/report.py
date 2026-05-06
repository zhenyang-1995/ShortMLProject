"""
Backtest Report Generator

Generate performance metrics and reports from backtest results.
"""

from datetime import date
from typing import List, Dict
from statistics import mean, stdev

from .engine import BacktestResult, Trade, DailyRecord


class ReportGenerator:
    """Generate backtest reports"""
    
    @staticmethod
    def generate(result: BacktestResult) -> Dict:
        """
        Generate comprehensive backtest report
        
        Returns:
            Dict with all metrics
        """
        metrics = {}
        
        # Basic returns
        metrics['total_return'] = result.total_return()
        metrics['final_assets'] = result.final_assets
        
        trading_days = len(result.daily_records)
        if trading_days > 0:
            metrics['annualized_return'] = result.annualized_return(trading_days)
        
        # Trade statistics
        buy_trades = [t for t in result.trades if t.action == 'BUY']
        sell_trades = [t for t in result.trades if t.action == 'SELL']
        
        metrics['total_trades'] = len(buy_trades)
        metrics['total_sells'] = len(sell_trades)
        
        # Win rate & P&L
        if sell_trades:
            pnl_list = []
            # Match buy/sell pairs
            trade_pairs = ReportGenerator._match_trades(result.trades)
            
            wins = 0
            losses = 0
            total_profit = 0.0
            total_loss = 0.0
            
            for buy, sell in trade_pairs:
                pnl = (sell.price - buy.price) / buy.price
                pnl_list.append(pnl)
                
                if pnl > 0:
                    wins += 1
                    total_profit += pnl
                else:
                    losses += 1
                    total_loss += abs(pnl)
            
            metrics['win_rate'] = wins / len(trade_pairs) if trade_pairs else 0
            metrics['avg_profit'] = total_profit / wins if wins > 0 else 0
            metrics['avg_loss'] = total_loss / losses if losses > 0 else 0
            metrics['pl_ratio'] = metrics['avg_profit'] / metrics['avg_loss'] if metrics['avg_loss'] > 0 else 999
            
            # Exit reasons
            exit_reasons = {}
            for _, sell in trade_pairs:
                reason = sell.reason or 'UNKNOWN'
                exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
            metrics['exit_reasons'] = exit_reasons
        
        # Drawdown
        if result.daily_records:
            max_dd, max_dd_date = ReportGenerator._calc_max_drawdown(result.daily_records)
            metrics['max_drawdown'] = max_dd
            metrics['max_drawdown_date'] = max_dd_date
            
            # Sharpe ratio
            daily_returns = []
            for i in range(1, len(result.daily_records)):
                r = (result.daily_records[i].total_assets - result.daily_records[i-1].total_assets) / result.daily_records[i-1].total_assets
                daily_returns.append(r)
            
            if daily_returns:
                avg_return = mean(daily_returns)
                return_std = stdev(daily_returns) if len(daily_returns) > 1 else 0
                metrics['sharpe_ratio'] = (avg_return / return_std * (252 ** 0.5)) if return_std > 0 else 0
                metrics['avg_daily_return'] = avg_return
            
            # Position statistics
            metrics['avg_positions'] = mean(r.num_positions for r in result.daily_records)
            metrics['max_positions'] = max(r.num_positions for r in result.daily_records)
        
        return metrics
    
    @staticmethod
    def print_report(result: BacktestResult):
        """Print formatted report"""
        metrics = ReportGenerator.generate(result)
        
        print("=" * 60)
        print("BACKTEST REPORT")
        print("=" * 60)
        print(f"Initial Capital:  {result.initial_capital:,.0f}")
        print(f"Final Assets:     {result.final_assets:,.0f}")
        print(f"Total Return:     {metrics.get('total_return', 0)*100:+.2f}%")
        print(f"Annualized:       {metrics.get('annualized_return', 0)*100:+.2f}%")
        print()
        print(f"Total Trades:     {metrics.get('total_trades', 0)}")
        print(f"Win Rate:         {metrics.get('win_rate', 0)*100:.1f}%")
        print(f"Avg Profit:       {metrics.get('avg_profit', 0)*100:+.2f}%")
        print(f"Avg Loss:         {metrics.get('avg_loss', 0)*100:+.2f}%")
        print(f"P/L Ratio:        {metrics.get('pl_ratio', 0):.2f}")
        print()
        print(f"Max Drawdown:     {metrics.get('max_drawdown', 0)*100:.2f}%")
        print(f"Sharpe Ratio:     {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"Avg Positions:    {metrics.get('avg_positions', 0):.1f}")
        print()
        
        if 'exit_reasons' in metrics:
            print("Exit Reasons:")
            for reason, count in metrics['exit_reasons'].items():
                print(f"  {reason}: {count}")
        
        print("=" * 60)
    
    @staticmethod
    def _match_trades(trades: List[Trade]) -> List:
        """Match buy/sell pairs by code.
        
        Supports partial sells: partial sells are matched with the buy
        but the buy stays in queue for subsequent sells.
        """
        pairs = []
        buy_queue = {}
        
        for t in trades:
            if t.action == 'BUY':
                if t.code not in buy_queue:
                    buy_queue[t.code] = []
                buy_queue[t.code].append(t)
            elif t.action == 'SELL':
                if t.code in buy_queue and buy_queue[t.code]:
                    buy = buy_queue[t.code][0]  # Peek, don't pop yet
                    pairs.append((buy, t))
                    # Only remove buy if this is a full exit (not partial)
                    if not t.reason.startswith('PARTIAL'):
                        buy_queue[t.code].pop(0)
        
        return pairs
    
    @staticmethod
    def _calc_max_drawdown(daily_records: List[DailyRecord]) -> tuple:
        """Calculate maximum drawdown"""
        peak = daily_records[0].total_assets
        max_dd = 0.0
        max_dd_date = daily_records[0].date
        
        for r in daily_records:
            if r.total_assets > peak:
                peak = r.total_assets
            
            dd = (peak - r.total_assets) / peak
            if dd > max_dd:
                max_dd = dd
                max_dd_date = r.date
        
        return max_dd, max_dd_date
