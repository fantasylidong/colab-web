import asyncio

import pytest

from app.models import ColabAccount, RuntimeInstance, utcnow
from app.services.orchestrator import orchestrator


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['running', 'error', 'stopped'])
async def test_watch_from_pending_and_reattach(db_session, outcome):
    account = ColabAccount(name='watch-test')
    db_session.add(account)
    await db_session.flush()
    rt = RuntimeInstance(account_id=account.id, notebook_id='hello_gpu_test',
                         session_name='watch-test', gpu_type='G4', status='provisioning')
    db_session.add(rt)
    await db_session.commit()
    stream = orchestrator.watch_milestones(rt.id)
    first = asyncio.create_task(anext(stream))
    # Provisioning before create_session succeeds must not signal allocation.
    done, _ = await asyncio.wait({first}, timeout=0.05)
    assert not done
    if outcome == 'running':
        rt.allocated_at = utcnow()
        await db_session.commit()
        orchestrator.broadcast_status(rt.id, 'provisioning')
        assert (await asyncio.wait_for(first, 2))['event'] == 'allocated'
    rt.status = outcome
    await db_session.commit()
    orchestrator.broadcast_status(rt.id, outcome)
    result = await asyncio.wait_for(anext(stream) if outcome == 'running' else first, 2)
    assert result == {'runtime_id': rt.id, 'gpu_type': 'G4', 'event': outcome, 'status': outcome}
    assert [e async for e in stream] == []
    replay = [e['event'] async for e in orchestrator.watch_milestones(rt.id)]
    assert replay == (['allocated', 'running'] if outcome == 'running' else [outcome])
